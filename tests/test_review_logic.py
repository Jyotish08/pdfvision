from __future__ import annotations

import json
from typing import List, Optional

import pytest

from src.review.enforcer import (
    IncompleteReviewError,
    InvalidReviewActionError,
    MachineEvidenceMutationError,
    ReviewEnforcer,
)
from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.linking import LinkedBlock, LinkedDocument, LinkedPage
from src.schemas.review import ReviewDecision, ReviewedDocument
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
    text_spans: Optional[List[TextSpan]] = None,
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
        text_spans=text_spans or [],
    )


def make_page(
    blocks: List[LinkedBlock],
    page_number: int = 1,
    orphan_spans: Optional[List[TextSpan]] = None,
) -> LinkedPage:
    return LinkedPage(
        page_number=page_number,
        blocks=blocks,
        orphan_spans=orphan_spans or [],
        render_width_px=1000,
        render_height_px=1400,
        render_dpi=150,
    )


def make_doc(pages: List[LinkedPage]) -> LinkedDocument:
    return LinkedDocument(
        filename="review.pdf",
        total_pages=len(pages),
        render_dpi=150,
        pages=pages,
    )


def _verified_from_linked(doc: LinkedDocument):
    return ConsensusVerifier().verify(doc)


def _reviewed_from_linked(doc: LinkedDocument, *, auto_approve_safe: bool = True):
    verified = _verified_from_linked(doc)
    return ReviewEnforcer.load_from_verified(verified, auto_approve_safe=auto_approve_safe)


def test_safe_page_auto_approve():
    b1 = make_block("b1", BlockType.TITLE, make_bbox(80, 80, 920, 140), final_text="Title")
    b2 = make_block("b2", BlockType.TEXT, make_bbox(90, 170, 930, 260), final_text="Clean text")
    reviewed = _reviewed_from_linked(make_doc([make_page([b1, b2])]))
    page = reviewed.pages[0]

    assert page.needs_review is False
    assert page.page_review_decision == ReviewDecision.APPROVED
    ReviewEnforcer.finalize_document(reviewed)


def test_unsafe_page_blocked_until_blocks_resolved():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="X" * 140,
    )
    reviewed = _reviewed_from_linked(make_doc([make_page([fig])]), auto_approve_safe=False)
    page = reviewed.pages[0]
    unsafe = [b for b in page.blocks if not b.is_safe]

    assert page.needs_review is True
    assert page.page_review_decision == ReviewDecision.PENDING
    assert len(unsafe) == 1

    with pytest.raises(IncompleteReviewError):
        ReviewEnforcer.complete_page_review(page, reviewer_id="human-1")

    resolved = ReviewEnforcer.apply_block_review(
        page,
        unsafe[0].block_id,
        ReviewDecision.APPROVED,
        reviewer_id="human-1",
    )
    completed = ReviewEnforcer.complete_page_review(resolved, reviewer_id="human-1")
    assert completed.page_review_decision == ReviewDecision.APPROVED


def test_audit_trail_preserves_machine_final_text():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="MACHINE_TEXT",
    )
    reviewed = _reviewed_from_linked(make_doc([make_page([fig])]), auto_approve_safe=False)
    page = reviewed.pages[0]
    block = page.blocks[0]
    original_final = block.final_text

    updated = ReviewEnforcer.apply_block_review(
        page,
        block.block_id,
        ReviewDecision.CORRECTED,
        reviewer_id="human-1",
        corrected_text="HUMAN_OVERRIDE",
    )
    reviewed_block = updated.blocks[0]

    assert reviewed_block.final_text == original_final == "MACHINE_TEXT"
    assert reviewed_block.review is not None
    assert reviewed_block.review.corrected_text == "HUMAN_OVERRIDE"
    assert ReviewEnforcer.effective_block_text(reviewed_block) == "HUMAN_OVERRIDE"


def test_reject_block_preserves_machine_evidence_tree():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="KEEP_ME",
    )
    reviewed = _reviewed_from_linked(make_doc([make_page([fig])]), auto_approve_safe=False)
    page = reviewed.pages[0]
    before = page.model_dump()

    updated = ReviewEnforcer.apply_block_review(
        page,
        "f1",
        ReviewDecision.REJECTED,
        reviewer_id="human-1",
        reviewer_note="illegible",
    )
    after = updated.model_dump()

    assert after["blocks"][0]["final_text"] == before["blocks"][0]["final_text"]
    assert after["blocks"][0]["extracted_text"] == before["blocks"][0]["extracted_text"]
    assert after["blocks"][0]["bbox"] == before["blocks"][0]["bbox"]
    assert after["blocks"][0]["contradictions"] == before["blocks"][0]["contradictions"]
    assert after["blocks"][0]["review"]["decision"] == ReviewDecision.REJECTED.value


def test_incomplete_export_blocked_for_pending_page():
    b1 = make_block("b1", BlockType.TEXT, make_bbox(90, 100, 930, 220), final_text="ok")
    reviewed = _reviewed_from_linked(make_doc([make_page([b1])]), auto_approve_safe=False)
    page = reviewed.pages[0]
    page.page_review_decision = ReviewDecision.PENDING

    with pytest.raises(IncompleteReviewError):
        ReviewEnforcer.finalize_document(reviewed)


def test_machine_evidence_mutation_rejected():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="ORIGINAL",
    )
    reviewed = _reviewed_from_linked(make_doc([make_page([fig])]), auto_approve_safe=False)
    original_page = reviewed.pages[0]
    tampered_page = original_page.model_copy(deep=True)
    tampered_page.blocks[0].final_text = "TAMPERED"

    with pytest.raises(MachineEvidenceMutationError):
        ReviewEnforcer.assert_page_machine_unchanged(original_page, tampered_page)


def test_reject_machine_field_updates_in_payload():
    with pytest.raises(MachineEvidenceMutationError):
        ReviewEnforcer.reject_machine_field_updates({"final_text": "hack"})


def test_export_json_preserves_verified_and_review_layers():
    fig = make_block(
        "f1",
        BlockType.FIGURE,
        make_bbox(100, 100, 300, 220),
        final_text="MACHINE",
    )
    reviewed = _reviewed_from_linked(make_doc([make_page([fig])]), auto_approve_safe=False)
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
    finalized = ReviewEnforcer.finalize_document(reviewed)

    payload = json.loads(finalized.model_dump_json())
    block = payload["pages"][0]["blocks"][0]
    assert block["final_text"] == "MACHINE"
    assert block["review"]["corrected_text"] == "HUMAN"
    assert payload["pages"][0]["page_review_decision"] == ReviewDecision.APPROVED.value
