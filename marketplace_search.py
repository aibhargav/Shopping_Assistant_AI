import asyncio
import json
import logging
import math

import re
from collections import Counter
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

from playwright.async_api import async_playwright
from utils.logger import get_logger

logger = get_logger(__name__)
logger.setLevel(logging.DEBUG)


# ============================================================
# CONFIGURATION
# ============================================================

AMAZON_URL = "https://www.amazon.in"
FLIPKART_URL = "https://www.flipkart.com"

# Maximum exact-match organic products retained from each marketplace.
MAX_RESULTS_PER_MARKETPLACE = 40
MAX_PAGES_PER_MARKETPLACE = 5
SCROLL_PAUSE_MS = 900
MAX_SCROLL_STEPS = 12  # hard stop for lazy-load scrolling on one page

# "minimum": a query for 16 GB RAM accepts 16 GB or more (32 GB is fine).
# "exact":   a query for 16 GB RAM accepts only 16 GB (previous behaviour).
RAM_MATCH_MODE = "minimum"

# Bayesian rating prior: prevents a 5.0 rating from one review
# automatically outranking a 4.5 rating from hundreds of reviews.
RATING_PRIOR_MEAN = 4.0
RATING_PRIOR_COUNT = 50


# ============================================================
# COMMON HELPERS
# ============================================================

def clean_text(text):
    return " ".join(text.split()) if text else ""


def extract_price(text):
    """Extract the first rupee price from listing text."""
    if not text:
        return None

    match = re.search(r"₹\s*[\d,]+(?:\.\d{1,2})?", text)
    return match.group(0).strip() if match else None


def price_to_number(price):
    if not price:
        return None

    number = re.sub(r"[^\d.]", "", price.replace(",", ""))
    try:
        return float(number) if number else None
    except ValueError:
        return None


# ------------------------------------------------------------
# Rating / rating-count parsing
# ------------------------------------------------------------

# Amazon always writes "4.5 out of 5 stars". The bare "x/5" form used by
# the old code was removed: it matched spec text such as "LPDDR5/512GB".
_STARS_RE = re.compile(
    r"(?<![\w.])([0-5](?:\.\d)?)\s*out of 5(?:\s*stars?)?", re.IGNORECASE
)

# Stars phrase optionally followed IMMEDIATELY by "(count)". The count must
# touch the stars phrase, so "(2026)" in a title or "(35.56 cm)" can never
# be taken for a rating count.
_STARS_WITH_COUNT_RE = re.compile(
    r"(?<![\w.])([0-5](?:\.\d)?)\s*out of 5(?:\s*stars?)?"
    r"(?:\s*\(\s*(\d[\d,]*(?:\.\d+)?\s*[KkMm]?\+?)\s*\))?",
    re.IGNORECASE,
)

_COUNT_TEXT_RE = re.compile(
    r"^\(?\s*(\d[\d,]*(?:\.\d+)?)\s*([KkMm]?)\s*\+?\s*\)?"
    r"(?:\s*(?:global\s+)?ratings?)?$",
    re.IGNORECASE,
)

# Flipkart leaf-text nodes joined with "|", e.g.
#   "...|4.2|4,359 Ratings & 467 Reviews|..."
# also tolerates the nodes being fused: "4.24,359 Ratings & 467 Reviews".
_FLIPKART_RATING_RE = re.compile(
    r"(?:^|\|)\s*([0-5](?:\.\d)?)\s*\|?\s*(\d[\d,]*)\s+Ratings?\b"
    r"(?:\s*\|?\s*&\s*\|?\s*(\d[\d,]*)\s+Reviews?)?",
    re.IGNORECASE,
)


def _valid_rating(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 <= number <= 5 else None


def parse_count_value(number_text, suffix=""):
    try:
        value = float(number_text.replace(",", ""))
        suffix = (suffix or "").lower()
        if suffix == "k":
            value *= 1_000
        elif suffix == "m":
            value *= 1_000_000
        return int(round(value))
    except (ValueError, AttributeError):
        return None


def parse_amazon_rating_text(text):
    """'4.5 out of 5 stars' -> 4.5. None if not reliably present."""
    if not text:
        return None
    match = _STARS_RE.search(clean_text(text))
    return _valid_rating(match.group(1)) if match else None


def parse_rating_count_text(text):
    """
    Parse a rating-count label: '2', '1,234', '1K+', '1.2K', '10,000+',
    '50+', '(541)', '541 ratings'. Anything else (prices, specs) -> None.
    """
    t = clean_text(text)
    if not t or "₹" in t:
        return None
    match = _COUNT_TEXT_RE.match(t)
    if not match:
        return None
    number, suffix = match.group(1), match.group(2)
    if "." in number and not suffix:  # '4.5' is not a count
        return None
    return parse_count_value(number, suffix)


def parse_flipkart_rating(texts):
    """
    Parse (rating, rating_count, review_count) from the card's leaf text
    nodes. Returns None when the 'N Ratings' block is not present.
    """
    joined = "|".join(clean_text(t) for t in (texts or []) if clean_text(t))
    match = _FLIPKART_RATING_RE.search(joined)
    if not match:
        return None
    rating = _valid_rating(match.group(1))
    if rating is None:
        return None
    return (
        rating,
        parse_count_value(match.group(2)),
        parse_count_value(match.group(3)) if match.group(3) else None,
    )


def parse_popularity(details, title="", rating_text=None, count_text=None,
                     texts=None):
    """
    Extract popularity signals where the marketplace exposes them.
    Missing values remain None; they are not fabricated as zero.

    details     : the card's text.
    title       : kept for backward compatibility. It is NOT searched any
                  more - titles contain specs ("LPDDR5/512GB", "(2026)")
                  that look like ratings and counts.
    rating_text : Amazon star label taken from the card's review block
                  DOM node (e.g. '4.5 out of 5 stars').
    count_text  : Amazon rating-count label from the same block.
    texts       : Flipkart card leaf text nodes (list of str).
    """
    text = clean_text(details)

    rating = None
    rating_count = None
    review_count = None
    purchase_count = None

    # 1. Structured Amazon values (DOM review block of this card).
    if rating_text:
        rating = parse_amazon_rating_text(rating_text)
        if rating is not None and count_text:
            rating_count = parse_rating_count_text(count_text)

    # 2. Flipkart: leaf text nodes of this card.
    if rating is None and texts:
        flipkart = parse_flipkart_rating(texts)
        if flipkart:
            rating, rating_count, review_count = flipkart

    # 3. Text fallback (Amazon): the stars phrase is required, and the
    #    count must directly follow it.
    if rating is None:
        match = _STARS_WITH_COUNT_RE.search(text)
        if match:
            rating = _valid_rating(match.group(1))
            if rating is not None and match.group(2):
                rating_count = parse_rating_count_text(match.group(2))
    elif rating_count is None:
        # Structured rating but no structured count: take the count from
        # the same card text only if it belongs to the same rating value.
        match = _STARS_WITH_COUNT_RE.search(text)
        if (
            match
            and match.group(2)
            and _valid_rating(match.group(1)) == rating
        ):
            rating_count = parse_rating_count_text(match.group(2))

    # 4. Legacy Flipkart text fallback, only when no leaf texts supplied.
    if rating is None and not texts:
        legacy = re.search(
            r"\b([0-5](?:\.\d)?)\s*,?\s*(\d[\d,]*)\s+Ratings?"
            r"(?:\s*&\s*([\d,]+)\s+Reviews?)?",
            text,
            re.IGNORECASE,
        )
        if legacy:
            rating = _valid_rating(legacy.group(1))
            if rating is not None:
                rating_count = parse_count_value(legacy.group(2))
                if legacy.group(3):
                    review_count = parse_count_value(legacy.group(3))

    # If only a review count is shown, preserve it separately.
    if review_count is None:
        reviews_match = re.search(
            r"([\d,]+)\s+Reviews?\b", text, re.IGNORECASE
        )
        if reviews_match:
            review_count = parse_count_value(reviews_match.group(1))

    # Amazon-style purchase indicator: "300+ bought in past month".
    bought_match = re.search(
        r"([\d,.]+)\s*([KkMm]?)\+?\s+bought\s+in\s+past\s+month",
        text,
        re.IGNORECASE
    )
    if bought_match:
        purchase_count = parse_count_value(
            bought_match.group(1), bought_match.group(2)
        )

    return {
        "rating": rating,
        "rating_count": rating_count,
        "review_count": review_count,
        "purchase_count": purchase_count,
    }


# ------------------------------------------------------------
# Query requirements
# ------------------------------------------------------------

def parse_query_requirements(query):
    """
    Detect explicit requirements from the user's query.
    The exact original query is still submitted unchanged to both sites.
    """
    text = query.lower()
    requirements = {
        "brand": None,
        "ram_gb": None,
        "storage_gb": None,
        "storage_type": None,
        "processor": None,
        "max_price": None,
        "require_amd": False,
    }

    brands = [
        "dell", "hp", "lenovo", "asus", "acer", "apple",
        "msi", "samsung", "lg", "microsoft"
    ]
    for brand in brands:
        if re.search(rf"\b{re.escape(brand)}\b", text):
            requirements["brand"] = brand
            break

    ram_match = re.search(
        r"\b(\d{1,3})\s*gb\s*(?:ram|memory)\b", text
    )
    if ram_match:
        requirements["ram_gb"] = int(ram_match.group(1))

    storage_match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(tb|gb)\s*(ssd|hdd|storage)\b",
        text
    )
    if storage_match:
        amount = float(storage_match.group(1))
        unit = storage_match.group(2)
        requirements["storage_gb"] = int(
            amount * 1024 if unit == "tb" else amount
        )
        if storage_match.group(3) in {"ssd", "hdd"}:
            requirements["storage_type"] = storage_match.group(3)

    processor_match = re.search(
        r"\b(ryzen\s*[3579]|core\s*i[3579]|core\s*[3579]|"
        r"intel\s*ultra\s*[3579]|snapdragon\s*[a-z0-9-]+)\b",
        text,
        re.IGNORECASE
    )
    if processor_match:
        requirements["processor"] = re.sub(
            r"\s+", " ", processor_match.group(1).lower()
        )
    else:
        # Shorthand "R5" in the query means Ryzen 5.
        short = re.search(r"\br([3579])\b", text)
        if short:
            requirements["processor"] = f"ryzen {short.group(1)}"

    requirements["require_amd"] = bool(
        re.search(r"\bamd\b", text)
    )

    price_match = re.search(
        r"(?:under|below|less than|upto|up to|within|<=?)\s*"
        r"(?:₹\s*)?([\d,]+)",
        text,
        re.IGNORECASE
    )
    if price_match:
        requirements["max_price"] = int(
            price_match.group(1).replace(",", "")
        )

    return requirements


# ------------------------------------------------------------
# RAM matching
# ------------------------------------------------------------

# Sizes that really are laptop RAM. Filters out storage-looking values
# such as 250/256/500/512 GB that can appear in "x GB / y GB" pairs.
_RAM_SIZES = {2, 3, 4, 6, 8, 12, 16, 18, 20, 24, 32, 36, 40, 48, 64, 96, 128}

# Words just before a number that mean "capacity you could upgrade to",
# not the RAM that ships with the laptop.
_RAM_UPGRADE_CONTEXT = re.compile(
    r"(?:up\s*to|upto|upgrad\w*|expand\w*|extend\w*|max(?:imum)?\.?|"
    r"supports?)\s*(?:to\s*)?$",
    re.IGNORECASE,
)

_RAM_PATTERNS = [
    # "16GB RAM", "16 GB DDR5 RAM", "16GB DDR5 5500MHz RAM", "16GB LPDDR5 Ram"
    re.compile(
        r"(?<![\d.])(\d{1,3})\s*gb\s*(?:(?:lp)?ddr\d[a-z]?)?\s*"
        r"(?:\d{3,5}\s*mhz\s*)?(?:ram|memory)\b",
        re.IGNORECASE,
    ),
    # "RAM: 16 GB", "Memory 16GB"
    re.compile(
        r"\b(?:ram|memory)(?:\s*size)?\s*[:\-]?\s*(\d{1,3})\s*gb\b"
        r"(?!\s*(?:ssd|hdd|nvme|emmc|storage|pcie|sata))",
        re.IGNORECASE,
    ),
    # "8 GB DDR5/512 GB SSD", "16GB LPDDR5"
    re.compile(
        r"(?<![\d.])(\d{1,3})\s*gb\s*(?:lp)?d?ddr\d[a-z]?\b", re.IGNORECASE
    ),
    # Spec pairs where RAM comes first: "(16 GB/512 GB SSD", "16GB, 512GB"
    re.compile(
        r"(?<![\d.])(\d{1,3})\s*gb\s*[/,]\s*(\d+(?:\.\d+)?)\s*(gb|tb)\b",
        re.IGNORECASE,
    ),
    # Space-separated pair that is followed by a storage word:
    # "Laptop 16 GB 512 GB SSD Windows 11"
    re.compile(
        r"(?<![\d.])(\d{1,3})\s*gb\s+(\d+(?:\.\d+)?)\s*(gb|tb)\s*"
        r"(?:ssd|hdd|nvme|emmc|ufs|storage)\b",
        re.IGNORECASE,
    ),
]


def extract_ram_gb_values(text):
    """
    Return the sorted RAM capacities (GB) stated in the text.
    Storage (SSD/HDD) sizes and 'upgradable to' figures are not returned.
    """
    text = clean_text(text)
    values = set()
    for index, pattern in enumerate(_RAM_PATTERNS):
        for match in pattern.finditer(text):
            prefix = text[max(0, match.start() - 24):match.start()]
            if _RAM_UPGRADE_CONTEXT.search(prefix):
                continue

            value = int(match.group(1))
            if value not in _RAM_SIZES:
                continue

            if index >= 3:
                # The pair is RAM/storage only if the second figure is
                # clearly larger (16 GB / 512 GB, not 512 GB / 1 TB).
                second = float(match.group(2))
                if match.group(3).lower() == "tb":
                    second *= 1024
                if second <= value:
                    continue

            values.add(value)
    return sorted(values)


def ram_requirement_failure(text, required_gb, mode=None):
    """Return a failure reason, or None when the RAM requirement is met."""
    mode = mode or RAM_MATCH_MODE
    values = extract_ram_gb_values(text)
    if not values:
        return f"{required_gb} GB RAM not confirmed"

    if mode == "exact":
        if required_gb in values:
            return None
    elif max(values) >= required_gb:
        return None

    stated = "/".join(str(v) for v in values)
    return f"RAM {stated} GB does not meet {required_gb} GB"


# ------------------------------------------------------------
# Processor matching
# ------------------------------------------------------------

def _amd_r_model(series):
    # AMD shorthand with an AMD-style 4-digit model: "R5-7520U", "R5 5500U".
    return rf"\br{series}[-\s]?\d{{4}}[a-z]{{0,2}}\b"


def processor_matches(processor, text):
    """
    Match a requested processor against listing text.
    'ryzen 5' matches 'Ryzen 5', 'Ryzen R5', 'Ryzen5', 'Ryzen AI 5' and the
    AMD shorthand 'R5-7520U', but never Ryzen 3/7/9.
    """
    wanted = clean_text(processor).lower()
    if not wanted:
        return True

    ryzen = re.fullmatch(r"ryzen\s*(?:ai\s*)?([3579])", wanted)
    if ryzen:
        series = ryzen.group(1)
        patterns = [
            rf"\bryzen\s*(?:ai\s*)?r?\s*{series}\b",
            _amd_r_model(series),
        ]
    else:
        core_i = re.fullmatch(r"core\s*i([3579])", wanted)
        core_n = re.fullmatch(r"core\s*([3579])", wanted)
        if core_i:
            series = core_i.group(1)
            patterns = [
                rf"\bcore\s*i\s*{series}\b",
                rf"\bi{series}[-\s]?\d{{3,5}}[a-z]{{0,2}}\b",
                rf"\bi{series}\b",
            ]
        elif core_n:
            series = core_n.group(1)
            patterns = [
                rf"(?<!hexa )(?<!quad )(?<!octa )(?<!dual )"
                rf"\bcore\s*{series}\b(?!\s*i)"
            ]
        else:
            patterns = [
                r"\b" + re.escape(wanted).replace(r"\ ", r"\s*") + r"\b"
            ]

    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def amd_confirmed(text):
    """AMD is confirmed by the word 'AMD' or an AMD-only 'R5-7520U' model."""
    return bool(
        re.search(r"\bamd\b", text, re.IGNORECASE)
        or re.search(r"\br[3579][-\s]?\d{4}[a-z]{0,2}\b", text, re.IGNORECASE)
    )


# ------------------------------------------------------------
# Product filtering
# ------------------------------------------------------------

def product_match_reasons(product, requirements):
    """
    Return explicit reasons a listing fails strict matching.
    An unavailable field is not silently treated as a match.
    """
    searchable_text = clean_text(
        f"{product.get('title', '')} {product.get('details', '')}"
    ).lower()
    failures = []

    brand = requirements.get("brand")
    if brand and not re.search(
        rf"\b{re.escape(brand)}\b", searchable_text
    ):
        failures.append(f"brand '{brand}' not found")

    ram_gb = requirements.get("ram_gb")
    if ram_gb is not None:
        ram_failure = ram_requirement_failure(searchable_text, ram_gb)
        if ram_failure:
            failures.append(ram_failure)

    processor = requirements.get("processor")
    if processor and not processor_matches(processor, searchable_text):
        failures.append(f"processor '{processor}' not found")

    if requirements.get("require_amd") and not amd_confirmed(searchable_text):
        failures.append("AMD requirement not confirmed")

    storage_gb = requirements.get("storage_gb")
    if storage_gb is not None:
        # Normalize 1 TB and 1024 GB as equivalent.
        storage_found = False
        if storage_gb >= 1024:
            storage_found = bool(
                re.search(r"\b1\s*tb\b", searchable_text)
                or re.search(r"\b1024\s*gb\b", searchable_text)
            )
        else:
            storage_found = bool(
                re.search(rf"\b{storage_gb}\s*gb\b", searchable_text)
            )
        if not storage_found:
            failures.append(f"{storage_gb} GB storage not confirmed")

    storage_type = requirements.get("storage_type")
    if storage_type and storage_type not in searchable_text:
        failures.append(f"{storage_type.upper()} storage not confirmed")

    max_price = requirements.get("max_price")
    if max_price is not None:
        actual_price = price_to_number(product.get("price"))
        if actual_price is None:
            failures.append("current price unavailable")
        elif actual_price > max_price:
            failures.append(
                f"price ₹{actual_price:,.0f} exceeds ₹{max_price:,.0f}"
            )

    return failures


def is_relevant_product(product, requirements):
    return not product_match_reasons(product, requirements)


def is_amazon_sponsored(card_data):
    title = card_data.get("title", "")
    image_text = " ".join(card_data.get("images", []))
    links_text = " ".join(
        link.get("href", "") for link in card_data.get("links", [])
    )
    card_text = card_data.get("cardText", "")

    if re.search(
        r"\bsponsored\b",
        f"{title} {image_text} {card_text[:500]}",
        re.IGNORECASE
    ):
        return True

    if "/sspa/click" in links_text.lower():
        return True

    return bool(card_data.get("sponsored_marker"))


# ------------------------------------------------------------
# Flipkart sponsored detection, titles and listing keys
# ------------------------------------------------------------

# fm= values that explicitly name an ad placement. Any other value is
# logged but NOT treated as sponsored: the old rule "anything that is not
# 'organic' is an ad" classified every card on result pages 2-5 as
# sponsored (see README / analysis).
_FLIPKART_AD_FM_MARKERS = ("sponsor", "advert", "promot", "adunit")
_FLIPKART_BADGE_RE = re.compile(
    r"^(?:sponsored|ad|ads|promoted|advertisement)$", re.IGNORECASE
)


def flipkart_sponsored_reason(texts, product_url, card_text=None):
    """
    Return a short reason string if the card is an ad, else None.
    - an explicit badge: a leaf text node that is exactly 'Sponsored'/'Ad'
    - the word 'sponsored' anywhere in the card text
    - an fm= URL parameter that names an ad placement
    """
    for text in texts or []:
        if _FLIPKART_BADGE_RE.match(clean_text(text)):
            return f"badge '{clean_text(text)}'"

    joined = card_text if card_text is not None else " ".join(texts or [])
    if re.search(r"\bsponsored\b", joined or "", re.IGNORECASE):
        return "text contains 'sponsored'"

    fm_values = parse_qs(urlparse(product_url or "").query).get("fm", [])
    for value in fm_values:
        if any(marker in value.lower() for marker in _FLIPKART_AD_FM_MARKERS):
            return f"fm={value}"

    return None


def is_flipkart_sponsored(card_text, product_url, texts=None):
    """Backward compatible wrapper around flipkart_sponsored_reason()."""
    return flipkart_sponsored_reason(
        texts, product_url, card_text=card_text
    ) is not None


_FLIPKART_NOISE_PREFIX = re.compile(
    r"^(?:add to compare|sponsored|bestseller|f-assured|assured)\s+",
    re.IGNORECASE,
)
_FLIPKART_CARD_TAIL = re.compile(
    r"\s(?=[0-5](?:\.\d)?[\d,]*\s+Ratings?\b)|\s(?=₹)", re.IGNORECASE
)
_FLIPKART_NOISE_ONLY = re.compile(
    r"^(?:add to compare|sponsored|ad|bestseller|assured|f-assured)$",
    re.IGNORECASE,
)


def clean_flipkart_title(text):
    """Strip 'Add to Compare' style prefixes and anything from the rating
    or price block onward."""
    title = clean_text(text)
    previous = None
    while previous != title:
        previous = title
        title = _FLIPKART_NOISE_PREFIX.sub("", title)
    return _FLIPKART_CARD_TAIL.split(title, maxsplit=1)[0].strip()


def _looks_like_title(text):
    if len(text) < 8 or _FLIPKART_NOISE_ONLY.match(text):
        return False
    if re.search(r"\bRatings?\b|\bReviews?\b|₹|% off", text, re.IGNORECASE):
        return False
    if re.fullmatch(r"[\d.,\s]+", text):
        return False
    return True


def _is_truncated(text):
    return text.endswith("...") or text.endswith("…")


def choose_flipkart_title(candidates, texts=None):
    """
    Pick the product title from ordered candidates
    [{'src': ..., 'text': ...}] (anchor title attribute first, then known
    title elements, then image alt), falling back to the card's leaf text
    nodes. Prefers a full title over one cut off with '...'.
    """
    cleaned = []
    for candidate in candidates or []:
        title = clean_flipkart_title(candidate.get("text", ""))
        if _looks_like_title(title):
            cleaned.append(title)

    if not cleaned:
        for text in texts or []:
            title = clean_flipkart_title(text)
            if len(title) >= 15 and _looks_like_title(title):
                cleaned.append(title)
                break

    if not cleaned:
        return ""

    best = cleaned[0]
    if _is_truncated(best):
        stem = best.rstrip(".… ").rstrip()
        # Prefer the longest corroborating candidate that continues the
        # same title, rather than stopping at the first longer candidate.
        fuller = [
            other for other in cleaned[1:]
            if len(other) > len(stem)
            and other.startswith(stem)
            and not _is_truncated(other)
        ]
        if fuller:
            best = max(fuller, key=len)
    return best


def clean_flipkart_details(texts):
    kept = [
        clean_text(t) for t in texts or []
        if clean_text(t) and not _FLIPKART_NOISE_ONLY.match(clean_text(t))
    ]
    return clean_text(" ".join(kept))


def flipkart_listing_key(url):
    """Stable identity of a Flipkart listing: path + pid, no tracking
    parameters (srno, iid, ssid, otracker, ...)."""
    parsed = urlparse(url or "")
    pid = parse_qs(parsed.query).get("pid", [""])[0]
    return f"{parsed.path}?pid={pid}" if pid else parsed.path


def page_is_repeat(page_ids, seen_ids):
    """True when every card on this page was already seen on earlier
    pages - pagination is stuck and the loop must stop."""
    return bool(page_ids) and set(page_ids) <= set(seen_ids)


def with_page_param(url, page_number):
    parsed = urlparse(url)
    query = parse_qs(parsed.query, keep_blank_values=True)
    query["page"] = [str(page_number)]
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


# ------------------------------------------------------------
# Ranking (unrated products no longer get an artificial score)
# ------------------------------------------------------------

def calculate_ranking_score(product):
    """
    Confidence-adjusted rating score.
    Review/rating volume reduces the effect of tiny sample sizes.
    Purchase count and rating count are used as transparent tie-breakers.

    A product with no rating keeps adjusted_rating=None (no artificial
    score) and always sorts below every rated product; unrated products
    are ordered by their popularity signals only.
    """
    rating = product.get("rating")
    count = product.get("rating_count")
    # Preserve genuine zero counts; only unavailable (None) values use -1.
    popularity = tuple(
        value if value is not None else -1
        for value in (
            product.get("purchase_count"),
            product.get("rating_count"),
            product.get("review_count"),
        )
    )

    if rating is None:
        product["adjusted_rating"] = None
        return (0, 0.0) + popularity

    count = count or 0
    adjusted_rating = (
        (rating * count)
        + (RATING_PRIOR_MEAN * RATING_PRIOR_COUNT)
    ) / (count + RATING_PRIOR_COUNT)

    product["adjusted_rating"] = round(adjusted_rating, 3)
    return (1, adjusted_rating) + popularity


def rank_products(products):
    for product in products:
        product["adjusted_rating"] = None
        calculate_ranking_score(product)

    return sorted(products, key=calculate_ranking_score, reverse=True)


# ============================================================
# BROWSER HELPERS
# ============================================================

async def auto_scroll(page):
    """
    Scroll the results page top to bottom so lazy-loaded cards render.
    Bounded by MAX_SCROLL_STEPS and stops as soon as the page bottom is
    reached with an unchanged page height.
    """
    try:
        last_height = -1
        for _ in range(MAX_SCROLL_STEPS):
            height = await page.evaluate("() => document.body.scrollHeight")
            await page.evaluate(
                "() => window.scrollBy(0, Math.max(window.innerHeight * 0.9, 600))"
            )
            await page.wait_for_timeout(250)
            at_bottom = await page.evaluate(
                "() => window.innerHeight + window.scrollY"
                " >= document.body.scrollHeight - 4"
            )
            if at_bottom and height == last_height:
                break
            last_height = height
        await page.evaluate("() => window.scrollTo(0, 0)")
    except Exception as scroll_error:
        logger.warning("Scroll skipped: %s", scroll_error)


# ============================================================
# AMAZON SEARCH
# ============================================================

AMAZON_CARD_JS = """el => {
    const clean = s => (s || "").replace(/\\s+/g, " ").trim();
    const text = node => node
        ? (node.innerText || node.textContent || "").trim()
        : "";

    const titleSelectors = [
        '[data-cy="title-recipe"]',
        'h2 a span',
        'h2 span',
        'h2'
    ];

    let title = "";
    for (const selector of titleSelectors) {
        const node = el.querySelector(selector);
        const value = text(node);
        if (value) {
            title = value;
            break;
        }
    }

    const images = Array.from(el.querySelectorAll("img"))
        .map(img => img.getAttribute("alt") || "")
        .filter(Boolean);
    const imageUrls = Array.from(el.querySelectorAll("img"))
        .map(img => img.currentSrc || img.src || img.getAttribute("data-src") || "")
        .filter(url => url.startsWith("http://") || url.startsWith("https://"));

    const links = Array.from(el.querySelectorAll("a[href]"))
        .map(a => ({
            href: a.getAttribute("href") || "",
            title: a.getAttribute("title") || "",
            aria: a.getAttribute("aria-label") || ""
        }));

    const ids = [];
    const ownId = el.getAttribute("data-csa-c-item-id");
    if (ownId) ids.push(ownId);

    for (const node of el.querySelectorAll(
        '[data-csa-c-item-id*="amzn1.asin."]'
    )) {
        ids.push(node.getAttribute("data-csa-c-item-id") || "");
    }

    const priceNode = el.querySelector(".a-price .a-offscreen");

    // Rating and rating count come from this card's review block only,
    // never from title or specification text.
    const reviews = el.querySelector('[data-cy="reviews-block"]') || el;
    let ratingText = "";
    const ratingNode =
        reviews.querySelector('[aria-label*="out of 5 stars"]') ||
        reviews.querySelector('.a-icon-alt');
    if (ratingNode) {
        ratingText = clean(
            ratingNode.getAttribute("aria-label") || ratingNode.textContent
        );
    }

    let ratingCountText = "";
    for (const node of reviews.querySelectorAll(
        'a[aria-label], span[aria-label]'
    )) {
        const label = clean(node.getAttribute("aria-label"));
        if (/^\\(?[\\d.,]+\\s*[KkMm]?\\+?\\)?\\s*(global\\s+)?ratings?$/i
                .test(label)) {
            ratingCountText = label;
            break;
        }
    }
    if (!ratingCountText) {
        const countSpan = reviews.querySelector('span.s-underline-text');
        if (countSpan) ratingCountText = clean(countSpan.textContent);
    }

    return {
        title,
        images,
        imageUrls,
        links,
        ids,
        priceText: text(priceNode),
        ratingText,
        ratingCountText,
        cardText: el.innerText || el.textContent || "",
        sponsored_marker: Boolean(
            el.querySelector(
                '.s-featured-result-item, ' +
                '[data-component-type="sp-sponsored-result"]'
            )
        ),
        html: el.outerHTML || ""
    };
}"""


async def extract_amazon_card(card):
    return await card.evaluate(AMAZON_CARD_JS)


async def search_amazon(page, query):
    logger.info("=" * 70)
    logger.info("AMAZON SEARCH")
    logger.info("=" * 70)
    logger.info("Amazon search started | query=%r", query)

    products = []
    seen_asins = set()
    requirements = parse_query_requirements(query)
    stats = Counter()
    search_failed = False
    search_error = None
    search_error = None
    navigation_response_statuses = []

    try:
        navigation_frame = page.main_frame

        def record_navigation_response(response):
            if (
                response.request.is_navigation_request()
                and response.frame == navigation_frame
            ):
                navigation_response_statuses.append(response.status)

        page.on("response", record_navigation_response)
        logger.info("Amazon page navigation started | url=%s", AMAZON_URL)
        response = await page.goto(
            AMAZON_URL, wait_until="domcontentloaded", timeout=60000
        )
        logger.info(
            "Amazon page load completed | http_status=%s | url=%s",
            response.status if response else None,
            response.url if response else AMAZON_URL,
        )
        search_box = page.locator("#twotabsearchtextbox")
        await search_box.wait_for(state="visible", timeout=15000)
        await search_box.fill(query)
        logger.info("Submitting Amazon search query | query=%r", query)
        await search_box.press("Enter")
        await page.wait_for_selector(
            'div[data-component-type="s-search-result"]',
            timeout=25000
        )
        initial_container_count = await page.locator(
            'div[data-component-type="s-search-result"]'
        ).count()
        logger.info(
            "Amazon search results detected | containers=%d | "
            "navigation_http_status=%s",
            initial_container_count,
            (
                navigation_response_statuses[-1]
                if navigation_response_statuses
                else None
            ),
        )

        for page_number in range(1, MAX_PAGES_PER_MARKETPLACE + 1):
            await page.wait_for_timeout(SCROLL_PAUSE_MS)
            await auto_scroll(page)
            cards = page.locator(
                'div[data-component-type="s-search-result"]'
            )
            card_count = await cards.count()
            stats["result_cards_seen"] += card_count
            logger.debug(
                "Amazon page %d: %d listing containers loaded",
                page_number,
                card_count,
            )
            logger.info(
                "Amazon product containers found | page=%d | count=%d",
                page_number,
                card_count,
            )
            logger.debug(
                "Amazon accepted listings so far: %d",
                len(products),
            )


            for index in range(card_count):
                if len(products) >= MAX_RESULTS_PER_MARKETPLACE:
                    break

                card = cards.nth(index)
                try:
                    card_data = await extract_amazon_card(card)

                    if is_amazon_sponsored(card_data):
                        stats["sponsored"] += 1
                        logger.debug(
                            "Skipping sponsored Amazon card %d.%d",
                            page_number,
                            index + 1,
                        )
                        continue

                    asin = None
                    for item_id in card_data["ids"]:
                        match = re.search(
                            r"([A-Z0-9]{10})$", item_id or ""
                        )
                        if match:
                            asin = match.group(1)
                            break

                    if not asin:
                        for link_data in card_data["links"]:
                            match = re.search(
                                r"/dp/([A-Z0-9]{10})",
                                link_data.get("href", "")
                            )
                            if match:
                                asin = match.group(1)
                                break

                    if not asin:
                        stats["missing_id"] += 1
                        logger.debug(
                            "Skipping Amazon card %d.%d: product ID unavailable",
                            page_number,
                            index + 1,
                        )
                        continue
                    if asin in seen_asins:
                        stats["duplicate"] += 1
                        continue

                    title = clean_text(card_data["title"])
                    if not title:
                        title = clean_text(
                            next(
                                (
                                    alt for alt in card_data["images"]
                                    if alt.strip()
                                ),
                                ""
                            )
                        )

                    if not title:
                        title = clean_text(
                            next(
                                (
                                    value
                                    for item in card_data["links"]
                                    for value in (
                                        item.get("title", ""),
                                        item.get("aria", "")
                                    )
                                    if value.strip()
                                ),
                                ""
                            )
                        )

                    if not title:
                        stats["missing_title"] += 1
                        logger.debug(
                            "Skipping Amazon card %d.%d: title unavailable",
                            page_number,
                            index + 1,
                        )
                        continue

                    details = clean_text(card_data["cardText"]) or title
                    price = extract_price(card_data["priceText"])
                    if not price:
                        price = extract_price(details)

                    product = {
                        "platform": "Amazon",
                        "title": title,
                        "price": price,
                        "url": f"https://www.amazon.in/dp/{asin}",
                        "image_url": (card_data.get("imageUrls") or [None])[0],
                        "details": details,
                        "asin": asin,
                    }
                    product.update(
                        parse_popularity(
                            details,
                            title,
                            rating_text=card_data.get("ratingText"),
                            count_text=card_data.get("ratingCountText"),
                        )
                    )
                    stats["parsed"] += 1

                    seen_asins.add(asin)
                    failures = product_match_reasons(product, requirements)
                    if failures:
                        stats["filtered"] += 1
                        logger.debug(
                            "Rejected Amazon product: %s | %s",
                            title[:85],
                            "; ".join(failures),
                        )
                        continue

                    products.append(product)
                    stats["accepted"] += 1
                    logger.debug(
                        "Accepted Amazon %d: %s | rating=%s | ratings=%s "
                        "| bought/month=%s",
                        len(products),
                        title[:95],
                        product["rating"],
                        product["rating_count"],
                        product["purchase_count"],
                    )

                except Exception as card_error:
                    stats["card_errors"] += 1
                    logger.exception(
                        "Amazon card parsing failed | page=%d | card=%d | "
                        "exception_type=%s | exception_message=%s",
                        page_number,
                        index + 1,
                        type(card_error).__name__,
                        str(card_error),
                    )

            if len(products) >= MAX_RESULTS_PER_MARKETPLACE:
                break

            # Move to the next Amazon results page when available.
            next_button = page.locator("a.s-pagination-next").first
            if await next_button.count() == 0:
                break

            next_class = (
                await next_button.get_attribute("class") or ""
            ).lower()
            next_href = await next_button.get_attribute("href")
            if "s-pagination-disabled" in next_class or not next_href:
                break

            await next_button.click()
            await page.wait_for_load_state(
                "domcontentloaded", timeout=20000
            )
            await page.wait_for_selector(
                'div[data-component-type="s-search-result"]',
                timeout=20000
            )

        logger.info(
            "Amazon search completed | status=success | extracted=%d | "
            "accepted=%d | rejected=%d | parse_errors=%d | cards_seen=%d | "
            "counts=%s | cap=%d",
            stats["parsed"],
            len(products),
            stats["filtered"],
            stats["card_errors"],
            stats["result_cards_seen"],
            {
                key: value for key, value in stats.items()
                if key not in {"result_cards_seen", "accepted", "parsed"}
            },
            MAX_RESULTS_PER_MARKETPLACE,
        )
        if not products:
            logger.warning(
                "Amazon returned an empty result | containers_seen=%d | "
                "counts=%s",
                stats["result_cards_seen"],
                {
                    key: value for key, value in stats.items()
                    if key not in {"result_cards_seen", "accepted", "parsed"}
                },
            )

    except Exception as error:
        search_failed = True
        search_error = error
        logger.exception(
            "Amazon search failed | exception_type=%s | exception_message=%s",
            type(error).__name__,
            str(error),
        )

    if search_failed:
        logger.error(
            "Amazon search returned after caught exception | "
            "final_status=failed | extracted=%d | accepted=%d | "
            "cards_seen=%d | counts=%s",
            stats["parsed"],
            len(products),
            stats["result_cards_seen"],
            {
                key: value for key, value in stats.items()
                if key not in {"result_cards_seen", "accepted", "parsed"}
            },
        )
    logger.info(
        "Final Amazon marketplace status | status=%s | returned_listings=%d",
        "failed" if search_failed else "success",
        len(products),
    )
    if search_failed:
        raise RuntimeError("Amazon marketplace search failed; retry may recover.") from search_error
    return rank_products(products)


# ============================================================
# FLIPKART SEARCH
# ============================================================

# Returns the card's leaf text nodes (so "4.2" and "4,359 Ratings" stay
# separate), title candidates in priority order, the product link and the
# price element text. Class-name selectors are only candidates; the
# anchor title attribute, image alt and text-node fallbacks do not depend
# on Flipkart's obfuscated class names.
FLIPKART_CARD_JS = """el => {
    const clean = s => (s || "").replace(/\\s+/g, " ").trim();
    const doc = el.ownerDocument;

    const texts = [];
    const walker = doc.createTreeWalker(el, 4);  // 4 = SHOW_TEXT
    while (walker.nextNode()) {
        const t = clean(walker.currentNode.nodeValue);
        if (t) texts.push(t);
    }

    const titleCandidates = [];
    const add = (src, value) => {
        value = clean(value);
        if (value) titleCandidates.push({src, text: value});
    };

    for (const a of el.querySelectorAll('a[href*="/p/"]')) {
        // Flipkart may truncate the visible text while retaining a fuller
        // title/accessible label on the product link (or vice versa).
        add("anchor-title", a.getAttribute("title"));
        add("anchor-aria", a.getAttribute("aria-label"));
        add("anchor-text", a.innerText || a.textContent);
    }
    for (const n of el.querySelectorAll('[title]')) {
        add("title-attr", n.getAttribute("title"));
    }
    for (const sel of [
        '[class*="KzDlHZ"]', '[class*="_4rR01T"]',
        '[class*="s1Q9rs"]', '[class*="wjcEIp"]'
    ]) {
        for (const n of el.querySelectorAll(sel)) {
            add("class:" + sel, n.textContent);
        }
    }
    for (const img of el.querySelectorAll("img[alt]")) {
        add("img-alt", img.getAttribute("alt"));
    }

    let priceText = "";
    for (const sel of [
        "._30jeq3", "._1_WHN1", "[class*='Nx9bqj']", "[class*='price']"
    ]) {
        const n = el.querySelector(sel);
        const value = n ? clean(n.textContent) : "";
        if (value.includes("₹")) { priceText = value; break; }
    }

    const link = el.querySelector('a[href*="/p/"]');
    const image = el.querySelector("img");
    const imageUrl = image ? (image.currentSrc || image.src || image.getAttribute("data-src") || "") : "";
    return {
        dataId: el.getAttribute("data-id") || "",
        href: link ? (link.getAttribute("href") || "") : "",
        imageUrl: (imageUrl.startsWith("http://") || imageUrl.startsWith("https://")) ? imageUrl : null,
        texts,
        titleCandidates,
        priceText
    };
}"""


async def extract_flipkart_card(card):
    return await card.evaluate(FLIPKART_CARD_JS)


async def go_to_next_flipkart_page(page, current_page_number):
    """
    Move to the next results page and CONFIRM the cards changed.
    Tries the Next link first, then the ?page=N URL. Returns False when
    there is no further page (or the page did not change).
    """
    first_id = await page.evaluate(
        "() => { const e = document.querySelector('div[data-id]');"
        " return e ? e.getAttribute('data-id') : null; }"
    )

    next_selectors = [
        "a._1LKTO3",
        "a[aria-label='Next']",
        "nav a:has-text('Next')",
        "a:has-text('Next')",
    ]
    navigated = False
    for selector in next_selectors:
        candidate = page.locator(selector).last
        try:
            if await candidate.count() > 0 and await candidate.is_visible():
                await candidate.scroll_into_view_if_needed(timeout=3000)
                await candidate.click(timeout=5000)
                navigated = True
                break
        except Exception:
            continue

    if not navigated:
        try:
            await page.goto(
                with_page_param(page.url, current_page_number + 1),
                wait_until="domcontentloaded",
                timeout=30000,
            )
            navigated = True
        except Exception as goto_error:
            logger.warning("Flipkart next page unavailable: %s", goto_error)
            return False

    try:
        await page.wait_for_function(
            "prev => { const e = document.querySelector('div[data-id]');"
            " return !!e && e.getAttribute('data-id') !== prev; }",
            arg=first_id,
            timeout=15000,
        )
    except Exception:
        logger.debug("Flipkart: results did not change after pagination; stopping")
        return False

    return True


async def search_flipkart(page, query):
    logger.info("=" * 70)
    logger.info("FLIPKART SEARCH")
    logger.info("=" * 70)
    logger.info("Flipkart search started | query=%r", query)

    products = []
    seen_listing_keys = set()   # listings already evaluated (dedupe)
    seen_card_ids = set()       # data-id of every card seen on any page
    logged_fm_values = set()
    requirements = parse_query_requirements(query)
    stats = Counter()
    search_failed = False

    try:
        await page.goto(
            FLIPKART_URL, wait_until="domcontentloaded", timeout=60000
        )
        search_box = page.locator('input[name="q"]').first
        await search_box.wait_for(state="visible", timeout=20000)
        await search_box.fill(query)
        await search_box.press("Enter")

        await page.locator("div[data-id]").first.wait_for(timeout=30000)

        for page_number in range(1, MAX_PAGES_PER_MARKETPLACE + 1):
            await page.wait_for_timeout(SCROLL_PAUSE_MS)
            await auto_scroll(page)
            cards = page.locator("div[data-id]")
            card_count = await cards.count()
            stats["result_cards_seen"] += card_count
            logger.debug(
                "Flipkart page %d: %d listing containers loaded",
                page_number,
                card_count,
            )

            page_ids = set()
            page_stats = Counter()

            for index in range(card_count):
                if len(products) >= MAX_RESULTS_PER_MARKETPLACE:
                    break

                try:
                    card_data = await extract_flipkart_card(cards.nth(index))
                    texts = card_data.get("texts", [])

                    card_id = card_data.get("dataId") or ""
                    if card_id:
                        page_ids.add(card_id)

                    href = card_data.get("href")
                    if not href:
                        page_stats["no_link"] += 1
                        continue

                    product_url = urljoin(FLIPKART_URL, href)

                    fm_values = parse_qs(
                        urlparse(product_url).query
                    ).get("fm", [])
                    for fm_value in fm_values:
                        if fm_value not in logged_fm_values:
                            logged_fm_values.add(fm_value)
                            logger.debug("Flipkart link fm= value seen: %s", fm_value)

                    reason = flipkart_sponsored_reason(texts, product_url)
                    if reason:
                        page_stats["sponsored"] += 1
                        logger.debug(
                            "Skipping sponsored Flipkart card %d.%d (%s)",
                            page_number,
                            index + 1,
                            reason,
                        )
                        continue

                    listing_key = flipkart_listing_key(product_url)
                    if listing_key in seen_listing_keys:
                        page_stats["duplicate"] += 1
                        continue

                    details = clean_flipkart_details(texts)
                    price = extract_price(card_data.get("priceText"))
                    if not price:
                        price = extract_price(details)

                    if not price:
                        # Cards near the bottom of a page can still be
                        # unrendered when first read. Bring the card into
                        # view and read it once more before giving up.
                        try:
                            card_locator = cards.nth(index)
                            await card_locator.scroll_into_view_if_needed(
                                timeout=3000
                            )
                            await page.wait_for_timeout(800)
                            card_data = await extract_flipkart_card(
                                card_locator
                            )
                            texts = card_data.get("texts", [])
                            details = clean_flipkart_details(texts)
                            price = extract_price(card_data.get("priceText"))
                            if not price:
                                price = extract_price(details)
                        except Exception as retry_error:
                            logger.debug(
                                "Flipkart price re-read failed: %s",
                                retry_error,
                            )
                        if not price:
                            page_stats["no_price"] += 1
                            logger.debug(
                                "No Flipkart price found after re-read; card text=%r",
                                details[:160],
                            )
                        else:
                            page_stats["price_recovered"] += 1

                    title = choose_flipkart_title(
                        card_data.get("titleCandidates"), texts
                    )

                    if not title:
                        page_stats["no_title"] += 1
                        logger.debug(
                            "Skipping Flipkart card %d.%d: title unavailable",
                            page_number,
                            index + 1,
                        )
                        continue

                    product = {
                        "platform": "Flipkart",
                        "title": title,
                        "price": price,
                        "url": product_url,
                        "image_url": card_data.get("imageUrl"),
                        "details": details[:1500],
                    }
                    product.update(
                        parse_popularity(details, title, texts=texts)
                    )

                    seen_listing_keys.add(listing_key)
                    failures = product_match_reasons(product, requirements)
                    if failures:
                        page_stats["rejected"] += 1
                        logger.debug(
                            "Rejected Flipkart product: %s | %s",
                            title[:85],
                            "; ".join(failures),
                        )
                        continue

                    page_stats["accepted"] += 1
                    products.append(product)
                    logger.debug(
                        "Accepted Flipkart %d: %s | rating=%s | ratings=%s "
                        "| bought/month=%s",
                        len(products),
                        title[:95],
                        product["rating"],
                        product["rating_count"],
                        product["purchase_count"],
                    )

                except Exception as card_error:
                    page_stats["error"] += 1
                    logger.exception(
                        "Flipkart card %d.%d failed",
                        page_number,
                        index + 1,
                    )

            stats.update(page_stats)
            logger.debug(
                "Flipkart page %d summary: %s",
                page_number,
                dict(page_stats),
            )

            if len(products) >= MAX_RESULTS_PER_MARKETPLACE:
                break

            # Safeguard: a page whose cards were all seen before means
            # pagination is stuck; stop instead of looping.
            if page_is_repeat(page_ids, seen_card_ids):
                logger.debug("Flipkart: page repeats earlier results; stopping")
                break
            seen_card_ids |= page_ids

            if page_number == MAX_PAGES_PER_MARKETPLACE:
                break

            if not await go_to_next_flipkart_page(page, page_number):
                break

        logger.info(
            "Flipkart search completed | status=success | results=%d | "
            "cards_seen=%d | filter_parse_counts=%s | cap=%d",
            len(products),
            stats["result_cards_seen"],
            {
                key: value for key, value in stats.items()
                if key not in {"result_cards_seen", "accepted", "price_recovered"}
            },
            MAX_RESULTS_PER_MARKETPLACE,
        )

    except Exception as error:
        search_failed = True
        search_error = error
        logger.exception("Flipkart search failed")

    if search_failed:
        logger.error(
            "Flipkart search returned after caught exception | results=%d | "
            "cards_seen=%d | filter_parse_counts=%s",
            len(products),
            stats["result_cards_seen"],
            {
                key: value for key, value in stats.items()
                if key not in {"result_cards_seen", "accepted", "price_recovered"}
            },
        )
    if search_failed:
        raise RuntimeError("Flipkart marketplace search failed; retry may recover.") from search_error
    return rank_products(products)


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_products(products):
    logger.info("#" * 88)
    logger.info("FINAL MARKETPLACE SEARCH RESULTS - RANKED")
    logger.info("#" * 88)

    if not products:
        logger.info("No exact matching organic products found")
        return

    for index, product in enumerate(products, start=1):
        logger.info("-" * 88)
        logger.info("RANK %d", index)
        logger.info("-" * 88)
        logger.info("Platform          : %s", product["platform"])
        logger.info("Title             : %s", product["title"])
        logger.info("Price             : %s", product["price"] or "Not available")
        rating_value = product.get("rating")
        logger.info(
            "Rating            : %s",
            rating_value if rating_value is not None else "Not available",
        )
        logger.info(
            "Ratings count     : %s",
            product.get("rating_count")
            if product.get("rating_count") is not None
            else "Not available",
        )
        logger.info(
            "Review count      : %s",
            product.get("review_count")
            if product.get("review_count") is not None
            else "Not available",
        )
        logger.info(
            "Bought/month      : %s",
            product.get("purchase_count")
            if product.get("purchase_count") is not None
            else "Not available",
        )
        adjusted_value = product.get("adjusted_rating")
        logger.info(
            "Adjusted rating   : %s",
            adjusted_value if adjusted_value is not None else "Not available",
        )
        logger.info("URL               : %s", product["url"])
        logger.info("Details           : %s", product["details"][:350])

    logger.info("=" * 88)
    logger.info("TOTAL EXACT ORGANIC MATCHES: %d", len(products))
    logger.info("=" * 88)


# ============================================================
# MAIN EXECUTION
# ============================================================

async def main():
    query = input("\nEnter your laptop search query: ").strip()

    if not query:
        logger.warning("Please enter a valid search query")
        return

    requirements = parse_query_requirements(query)
    logger.info("Detected strict requirements: %s", requirements)

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=False)

        try:
            amazon_page = await browser.new_page()
            flipkart_page = await browser.new_page()

            amazon_products = await search_amazon(amazon_page, query)
            flipkart_products = await search_flipkart(flipkart_page, query)

            all_products = rank_products(
                amazon_products + flipkart_products
            )
            display_products(all_products)

            output = {
                "original_query": query,
                "requirements": requirements,
                "max_results_per_marketplace": MAX_RESULTS_PER_MARKETPLACE,
                "amazon_count": len(amazon_products),
                "flipkart_count": len(flipkart_products),
                "total_products": len(all_products),
                "ranking": (
                    "rated products first by confidence_adjusted_rating; "
                    "ties and unrated products by purchase count, "
                    "rating count, and review count"
                ),
                "products": all_products,
            }

            with open(
                "marketplace_results.json",
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    output, file, indent=4, ensure_ascii=False
                )

            logger.info("Results saved to marketplace_results.json")

        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(main())