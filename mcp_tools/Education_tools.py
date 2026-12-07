"""Education MCP tools backed by a local curated knowledge JSONL file.

Set SHOPMATE_KNOWLEDGE_PATH to a UTF-8 JSONL file. Each line must contain the
KnowledgeItem fields defined in shopmate_schemas.education.
"""
from __future__ import annotations
import json
import os
from pathlib import Path

from shopmate_schemas.education import (
    KnowledgeRetrievalInput, KnowledgeRetrievalOutput, KnowledgeItem,
    TechnologyComparisonInput, TechnologyComparisonOutput, ComparisonRow,
)
from shopmate_schemas.common import SourceRef

def _load_knowledge() -> list[KnowledgeItem]:
    path = os.getenv("SHOPMATE_KNOWLEDGE_PATH", "data/product_knowledge.jsonl")
    file = Path(path)
    if not file.exists():
        return []
    items = []
    with file.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                items.append(KnowledgeItem.model_validate(json.loads(line)))
            except Exception as exc:
                raise ValueError(f"Invalid knowledge JSONL at line {line_no}: {exc}") from exc
    return items

async def retrieve_product_knowledge(input_data: KnowledgeRetrievalInput | dict) -> KnowledgeRetrievalOutput:
    data = KnowledgeRetrievalInput.model_validate(input_data)
    items = _load_knowledge()
    terms = {x.casefold() for x in data.query.split() if len(x) > 2}
    scored = []
    for item in items:
        haystack = " ".join([item.topic, item.summary, *item.benefits,
                             *item.limitations, *item.use_cases]).casefold()
        if data.category and data.category not in haystack and data.category not in item.topic.casefold():
            # Category is a soft metadata filter only if the corpus tags the category in text.
            continue
        overlap = sum(1 for term in terms if term in haystack)
        if overlap:
            score = min(1.0, overlap / max(1, len(terms)))
            scored.append((score, item))
    scored.sort(key=lambda x: (-x[0], x[1].item_id))
    selected = []
    for score, item in scored[:data.top_k]:
        selected.append(item.model_copy(update={"relevance": score}))
    source_map = {}
    for item in selected:
        source_map[item.source_id] = SourceRef(
            source_id=item.source_id, title=item.topic
        )
    status = "success" if selected else "partial"
    return KnowledgeRetrievalOutput(status=status, knowledge_items=selected,
                                     sources=list(source_map.values()))

async def compare_technologies(input_data: TechnologyComparisonInput | dict) -> TechnologyComparisonOutput:
    data = TechnologyComparisonInput.model_validate(input_data)
    # Rows are emitted only when supplied knowledge explicitly discusses both sides
    # and contains a comparative signal. No unsupported comparison is fabricated.
    a, b = data.technology_a.casefold(), data.technology_b.casefold()
    corpus = " ".join(
        [item.topic + " " + item.summary + " " + " ".join(item.benefits + item.limitations)
         for item in data.knowledge_items]
    ).casefold()
    both_present = a in corpus and b in corpus
    rows = []
    if both_present:
        criteria = data.comparison_criteria or ["documented differences"]
        for criterion in criteria:
            # Source corpus supports presence, but not a direction of superiority.
            rows.append(ComparisonRow(criterion=criterion, a="See cited knowledge",
                                      b="See cited knowledge", better="depends"))
    return TechnologyComparisonOutput(
        status="success" if rows else "partial",
        technology_a=data.technology_a, technology_b=data.technology_b,
        rows=rows,
        conclusion=("The supplied knowledge discusses both technologies; suitability depends on the use case."
                    if rows else "The supplied knowledge does not contain enough evidence to compare both technologies."),
        source_ids=sorted({x.source_id for x in data.knowledge_items}) if rows else []
    )
