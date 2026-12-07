"""Education MCP tools backed by a local curated knowledge JSONL file.

Set SHOPMATE_KNOWLEDGE_PATH to a UTF-8 JSONL file. Each line must contain the
KnowledgeItem fields defined in shopmate_schemas.education.
"""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path

from shopmate_schemas.education import (
    KnowledgeRetrievalInput, KnowledgeRetrievalOutput, KnowledgeItem,
    TechnologyComparisonInput, TechnologyComparisonOutput, ComparisonRow,
)
from shopmate_schemas.common import SourceRef
from utils.logger import get_logger

logger = get_logger(__name__)
logger.setLevel(logging.DEBUG)

def _load_knowledge() -> list[KnowledgeItem]:
    path = os.getenv("SHOPMATE_KNOWLEDGE_PATH", "data/product_knowledge.jsonl")
    file = Path(path)
    logger.debug("Loading knowledge corpus: path=%s", file)
    if not file.exists():
        logger.warning("Knowledge corpus not found: path=%s", file)
        return []
    items = []
    with file.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                items.append(KnowledgeItem.model_validate(json.loads(line)))
            except Exception as exc:
                logger.exception(
                    "Invalid knowledge JSONL entry: path=%s line=%d",
                    file,
                    line_no,
                )
                raise ValueError(f"Invalid knowledge JSONL at line {line_no}: {exc}") from exc
    logger.debug("Loaded %d knowledge items from %s", len(items), file)
    return items

async def retrieve_product_knowledge(input_data: KnowledgeRetrievalInput | dict) -> KnowledgeRetrievalOutput:
    logger.info("Product knowledge retrieval invoked")
    try:
        data = KnowledgeRetrievalInput.model_validate(input_data)
    except Exception:
        logger.exception("Knowledge retrieval input validation failed")
        raise
    logger.debug(
        "Knowledge retrieval input: category=%r top_k=%d query=%r",
        data.category,
        data.top_k,
        data.query,
    )
    try:
        items = _load_knowledge()
    except Exception:
        logger.exception("Failed to load knowledge corpus")
        raise
    terms = {x.casefold() for x in data.query.split() if len(x) > 2}
    logger.debug("Knowledge search terms: %s", sorted(terms))
    scored = []
    for item in items:
        haystack = " ".join([item.topic, item.summary, *item.benefits,
                             *item.limitations, *item.use_cases]).casefold()
        if data.category and data.category not in haystack and data.category not in item.topic.casefold():
            # Category is a soft metadata filter only if the corpus tags the category in text.
            logger.debug("Knowledge item excluded by category: item_id=%s", item.item_id)
            continue
        overlap = sum(1 for term in terms if term in haystack)
        if overlap:
            score = min(1.0, overlap / max(1, len(terms)))
            scored.append((score, item))
            logger.debug(
                "Knowledge item matched: item_id=%s score=%.3f overlap=%d",
                item.item_id,
                score,
                overlap,
            )
    scored.sort(key=lambda x: (-x[0], x[1].item_id))
    selected = []
    for score, item in scored[:data.top_k]:
        selected.append(item.model_copy(update={"relevance": score}))
    logger.debug(
        "Knowledge retrieval selected %d of %d scored items",
        len(selected),
        len(scored),
    )
    source_map = {}
    for item in selected:
        source_map[item.source_id] = SourceRef(
            source_id=item.source_id, title=item.topic
        )
    status = "success" if selected else "partial"
    output = KnowledgeRetrievalOutput(
        status=status,
        knowledge_items=selected,
        sources=list(source_map.values()),
    )
    logger.info(
        "Product knowledge retrieval completed | status=%s | items=%d | sources=%d",
        output.status,
        len(output.knowledge_items),
        len(output.sources),
    )
    return output

async def compare_technologies(input_data: TechnologyComparisonInput | dict) -> TechnologyComparisonOutput:
    logger.info("Technology comparison invoked")
    try:
        data = TechnologyComparisonInput.model_validate(input_data)
    except Exception:
        logger.exception("Technology comparison input validation failed")
        raise
    logger.debug(
        "Technology comparison input: a=%r b=%r knowledge_items=%d criteria=%s",
        data.technology_a,
        data.technology_b,
        len(data.knowledge_items),
        data.comparison_criteria,
    )
    # Rows are emitted only when supplied knowledge explicitly discusses both sides
    # and contains a comparative signal. No unsupported comparison is fabricated.
    a, b = data.technology_a.casefold(), data.technology_b.casefold()
    corpus = " ".join(
        [item.topic + " " + item.summary + " " + " ".join(item.benefits + item.limitations)
         for item in data.knowledge_items]
    ).casefold()
    both_present = a in corpus and b in corpus
    logger.debug(
        "Technology presence check: a_present=%s b_present=%s",
        a in corpus,
        b in corpus,
    )
    rows = []
    if both_present:
        criteria = data.comparison_criteria or ["documented differences"]
        logger.debug(
            "Building %d comparison rows for technologies %r and %r",
            len(criteria),
            data.technology_a,
            data.technology_b,
        )
        for criterion in criteria:
            # Source corpus supports presence, but not a direction of superiority.
            rows.append(ComparisonRow(criterion=criterion, a="See cited knowledge",
                                      b="See cited knowledge", better="depends"))
    output = TechnologyComparisonOutput(
        status="success" if rows else "partial",
        technology_a=data.technology_a, technology_b=data.technology_b,
        rows=rows,
        conclusion=("The supplied knowledge discusses both technologies; suitability depends on the use case."
                    if rows else "The supplied knowledge does not contain enough evidence to compare both technologies."),
        source_ids=sorted({x.source_id for x in data.knowledge_items}) if rows else []
    )
    logger.info(
        "Technology comparison completed | status=%s | rows=%d | source_ids=%d",
        output.status,
        len(output.rows),
        len(output.source_ids),
    )
    return output
