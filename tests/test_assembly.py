from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List, Optional

import pytest

from src.assemble.assembler import DocumentAssembler, IncompleteAssemblyError, export_markdown
from src.review.enforcer import ReviewEnforcer
from src.schemas.core import BoundingBox, TextSpan
from src.schemas.final import TextResolution
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.linking import LinkedBlock, LinkedDocument, LinkedPage
from src.schemas.review import ReviewDecision
from src.verify.consensus import ConsensusVerifier


def make_bbox(x0: float, y0: float, x1: float, y1: float) -> BoundingBox:
    return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


def make_span(text: str, x0: float, y0: float, x1: float, y1: float, page: int = 1) -> TextSpan:
    return TextSpan(text=text, bbox=make_bbox(x0, y0, x1, y1), page_number=page)


def make_block(
    block_id: str,
    block_type: BlockType,
    bbox: BoundingBox,
    page: int = 1,
    reading_order_index: int = 0,
    final_text: Optional[str] = None,
    text_source: str = "digital",
    linked_caption_id: Optional[str] = None,
) -> LinkedBlock:
    return LinkedBlock(
        block_id=block_id,
        block_type=block_type,
        bbox=bbox,
        page_number=page,
        confidence=0.95,
        detection_source=DetectionSource.SURYA,
        final_text=final_text,
        extracted_text=final_text,
        text_source=text_source,
        reading_order_index=reading_order_index,
        linked_caption_id=linked_caption_id,
    )


def make_page(blocks: List[LinkedBlock], page_number: int = 1) -> LinkedPage:
    return LinkedPage(
        page_number=page_number,
        blocks=blocks,
        orphan_spans=[],
        render_width_px=1000,
        render_height_px=1400,
        render_dpi=150,
    )


def make_doc(pages: List[LinkedPage]) -> LinkedDocument:
    return LinkedDocument(
        filename="assemble.pdf",
        total_pages=len(pages),
        render_dpi=150,
        pages=pages,
    )


def _reviewed(doc: LinkedDocument, *, auto_approve_safe: bool = True):
    verified = ConsensusVerifier().verify(doc)
    return ReviewEnforcer.load_from_verified(verified, auto_approve_safe=auto_approve_safe)


_FIXED_TIME = datetime(2026, 5, 29, 12, 0, 0, tzinfo=timezone.utc)


def test_fully_approved_document_assembles():
    b1 = make_block("b1", BlockType.TITLE, make_bbox(80, 80, 920, 140), final_text="Title")
    b2 = make_block("b2", BlockType.TEXT, make_bbox(90, 170, 930, 260), final_text="Body", reading_order_index=1)
    reviewed = _reviewed(make_doc([make_page([b1, b2])]))
    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)

    included = [b for p in final.pages for b in p.blocks if b.included_in_export]
    assert len(included) == 2
    assert included[0].export_text == "Title"
    assert included[1].export_text == "Body"
    assert final.metadata.included_block_count == 2
    assert final.metadata.excluded_block_count == 0


def test_corrected_block_uses_review_text_without_mutating_machine():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="MACHINE",
    )
    reviewed = _reviewed(make_doc([make_page([fig])]), auto_approve_safe=False)
    page = reviewed.pages[0]
    page = ReviewEnforcer.apply_block_review(
        page,
        "f1",
        ReviewDecision.CORRECTED,
        reviewer_id="human-1",
        corrected_text="HUMAN",
    )
    page = ReviewEnforcer.complete_page_review(page, reviewer_id="human-1")
    reviewed.pages = [page]

    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)
    block = final.pages[0].blocks[0]

    assert block.included_in_export is True
    assert block.export_text == "HUMAN"
    assert block.text_resolution == TextResolution.REVIEW_CORRECTION
    assert block.source.final_text == "MACHINE"
    assert block.source.review.corrected_text == "HUMAN"


def test_rejected_block_excluded_but_preserved_in_audit():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="DROP_ME",
    )
    b2 = make_block("b2", BlockType.TEXT, make_bbox(90, 300, 930, 400), final_text="Keep", reading_order_index=1)
    reviewed = _reviewed(make_doc([make_page([fig, b2])]), auto_approve_safe=False)
    page = reviewed.pages[0]
    page = ReviewEnforcer.apply_block_review(
        page, "f1", ReviewDecision.REJECTED, reviewer_id="human-1"
    )
    page = ReviewEnforcer.complete_page_review(page, reviewer_id="human-1")
    reviewed.pages = [page]

    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)
    rejected = next(b for b in final.pages[0].blocks if b.block_id == "f1")
    kept = next(b for b in final.pages[0].blocks if b.block_id == "b2")

    assert rejected.included_in_export is False
    assert rejected.text_resolution == TextResolution.EXCLUDED
    assert rejected.source.final_text == "DROP_ME"
    assert kept.included_in_export is True
    assert "f1" in final.metadata.excluded_block_ids

    md = export_markdown(final)
    assert "DROP_ME" not in md
    assert "Keep" in md


def test_pending_page_blocks_assembly():
    b1 = make_block("b1", BlockType.TEXT, make_bbox(90, 100, 930, 220), final_text="ok")
    reviewed = _reviewed(make_doc([make_page([b1])]), auto_approve_safe=False)
    assert reviewed.pages[0].page_review_decision == ReviewDecision.PENDING

    with pytest.raises(IncompleteAssemblyError):
        DocumentAssembler().assemble(reviewed)


def test_unsafe_pending_block_blocks_assembly():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="X" * 140,
    )
    reviewed = _reviewed(make_doc([make_page([fig])]), auto_approve_safe=False)
    reviewed.pages[0].page_review_decision = ReviewDecision.APPROVED

    with pytest.raises(IncompleteAssemblyError):
        DocumentAssembler().assemble(reviewed)


def test_machine_evidence_preserved_in_final_export():
    b1 = make_block("b1", BlockType.TEXT, make_bbox(90, 100, 930, 220), final_text="alpha")
    reviewed = _reviewed(make_doc([make_page([b1])]))
    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)

    payload = json.loads(final.model_dump_json())
    source = payload["pages"][0]["blocks"][0]["source"]
    assert source["final_text"] == "alpha"
    assert source["extracted_text"] == "alpha"
    assert "contradictions" in source


def test_deterministic_repeated_assembly():
    b1 = make_block("b1", BlockType.TITLE, make_bbox(80, 80, 920, 140), final_text="Title")
    b2 = make_block("b2", BlockType.TEXT, make_bbox(90, 170, 930, 260), final_text="Body", reading_order_index=1)
    reviewed = _reviewed(make_doc([make_page([b1, b2])]))
    assembler = DocumentAssembler()

    out_a = assembler.assemble(reviewed, assembled_at=_FIXED_TIME)
    out_b = assembler.assemble(reviewed, assembled_at=_FIXED_TIME)
    assert out_a.model_dump() == out_b.model_dump()


def test_page_and_block_ordering_stable():
    p1_b = make_block("p1b", BlockType.TEXT, make_bbox(10, 10, 100, 50), page=1, reading_order_index=1, final_text="p1")
    p1_a = make_block("p1a", BlockType.TITLE, make_bbox(10, 60, 100, 100), page=1, reading_order_index=0, final_text="P1")
    p2 = make_block("p2a", BlockType.TEXT, make_bbox(10, 10, 100, 50), page=2, final_text="P2")
    reviewed = _reviewed(make_doc([make_page([p1_b, p1_a], page_number=1), make_page([p2], page_number=2)]))
    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)

    assert [p.page_number for p in final.pages] == [1, 2]
    assert [b.block_id for b in final.pages[0].blocks] == ["p1a", "p1b"]


def test_provenance_retention_for_links_and_contradictions():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 500, 300),
        linked_caption_id="c1",
        final_text=None,
    )
    cap = make_block(
        "c1",
        BlockType.CAPTION,
        make_bbox(110, 500, 490, 560),
        reading_order_index=1,
        final_text="Figure 1",
    )
    reviewed = _reviewed(make_doc([make_page([fig, cap])]))
    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)
    fig_final = next(b for b in final.pages[0].blocks if b.block_id == "f1")

    assert fig_final.source.linked_caption_id == "c1"
    assert isinstance(fig_final.source.contradictions, list)


def test_markdown_export_only_includes_exported_blocks():
    b1 = make_block("b1", BlockType.TITLE, make_bbox(80, 80, 920, 140), final_text="Visible")
    reviewed = _reviewed(make_doc([make_page([b1])]))
    final = DocumentAssembler().assemble(reviewed, assembled_at=_FIXED_TIME)
    md = export_markdown(final)
    assert "Visible" in md
    assert md.startswith("# assemble.pdf")
