from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from src.schemas.layout import BlockType
from src.schemas.review import (
    BlockReview,
    ReviewDecision,
    ReviewedBlock,
    ReviewedDocument,
    ReviewedPage,
)
from src.schemas.verification import Severity, VerifiedBlock, VerifiedDocument, VerifiedPage


class ReviewError(Exception):
    """Base class for Phase 9 review enforcement errors."""


class IncompleteReviewError(ReviewError):
    """Raised when page or document review cannot be completed or exported."""


class MachineEvidenceMutationError(ReviewError):
    """Raised when a payload attempts to alter immutable machine evidence."""


class InvalidReviewActionError(ReviewError):
    """Raised when a human review action is invalid for the target block."""


# Fields that must never change after Phase 8 verification.
_MACHINE_IMMUTABLE_BLOCK_FIELDS: Set[str] = {
    "extracted_text",
    "ocr_text",
    "final_text",
    "bbox",
    "block_confidence",
    "contradictions",
    "is_safe",
    "block_id",
    "block_type",
    "page_number",
    "confidence",
    "detection_source",
    "text_spans",
    "ocr_spans",
    "text_source",
    "table_structure",
    "linked_caption_id",
    "linked_figure_id",
    "reading_order_index",
}

_MACHINE_IMMUTABLE_PAGE_FIELDS: Set[str] = {
    "page_confidence",
    "page_contradictions",
    "needs_review",
    "orphan_spans",
    "render_width_px",
    "render_height_px",
    "render_dpi",
    "page_number",
    "page_needs_review",
    "reading_order_ambiguous",
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _block_machine_snapshot(block: VerifiedBlock) -> Dict[str, Any]:
    return {k: block.model_dump().get(k) for k in _MACHINE_IMMUTABLE_BLOCK_FIELDS}


def _page_machine_snapshot(page: VerifiedPage) -> Dict[str, Any]:
    return {k: page.model_dump().get(k) for k in _MACHINE_IMMUTABLE_PAGE_FIELDS}


class ReviewEnforcer:
    """
    Phase 9 human review enforcement.

    All human corrections live in BlockReview / page_review_decision only.
    Machine evidence from Phase 8 remains immutable.
    """

    @staticmethod
    def unsafe_blocks_pending(page: ReviewedPage) -> List[ReviewedBlock]:
        pending: List[ReviewedBlock] = []
        for block in page.blocks:
            if block.is_safe:
                continue
            if block.review is None or block.review.decision == ReviewDecision.PENDING:
                pending.append(block)
        return pending

    @staticmethod
    def page_has_unresolved_critical(page: ReviewedPage) -> bool:
        for contradiction in page.page_contradictions:
            if contradiction.severity == Severity.CRITICAL:
                return True
        for block in page.blocks:
            for contradiction in block.contradictions:
                if contradiction.severity == Severity.CRITICAL:
                    if block.review is None or block.review.decision == ReviewDecision.PENDING:
                        return True
        return False

    @staticmethod
    def assert_block_machine_unchanged(
        original: VerifiedBlock,
        candidate: ReviewedBlock,
    ) -> None:
        original_dump = _block_machine_snapshot(original)
        candidate_dump = candidate.model_dump(exclude={"review"})
        for field in _MACHINE_IMMUTABLE_BLOCK_FIELDS:
            if original_dump.get(field) != candidate_dump.get(field):
                raise MachineEvidenceMutationError(
                    f"Attempted to mutate immutable machine field '{field}' on block "
                    f"{original.block_id}."
                )

    @staticmethod
    def assert_page_machine_unchanged(
        original: VerifiedPage,
        candidate: ReviewedPage,
    ) -> None:
        original_dump = _page_machine_snapshot(original)
        candidate_dump = candidate.model_dump(
            exclude={"blocks", "page_review_decision", "page_reviewer_id"}
        )
        for field in _MACHINE_IMMUTABLE_PAGE_FIELDS:
            if original_dump.get(field) != candidate_dump.get(field):
                raise MachineEvidenceMutationError(
                    f"Attempted to mutate immutable machine field '{field}' on page "
                    f"{original.page_number}."
                )
        if len(original.blocks) != len(candidate.blocks):
            raise MachineEvidenceMutationError(
                f"Block count changed on page {original.page_number}."
            )
        for orig_block, cand_block in zip(original.blocks, candidate.blocks):
            ReviewEnforcer.assert_block_machine_unchanged(orig_block, cand_block)

    @staticmethod
    def reject_machine_field_updates(updates: Dict[str, Any]) -> None:
        forbidden = set(updates.keys()) & (
            _MACHINE_IMMUTABLE_BLOCK_FIELDS | _MACHINE_IMMUTABLE_PAGE_FIELDS
        )
        if forbidden:
            raise MachineEvidenceMutationError(
                "Payload attempts to mutate immutable machine evidence fields: "
                + ", ".join(sorted(forbidden))
            )

    @staticmethod
    def apply_block_review(
        page: ReviewedPage,
        block_id: str,
        decision: ReviewDecision,
        reviewer_id: str,
        *,
        corrected_text: Optional[str] = None,
        corrected_block_type: Optional[BlockType] = None,
        reviewer_note: Optional[str] = None,
    ) -> ReviewedPage:
        if decision == ReviewDecision.PENDING:
            raise InvalidReviewActionError(
                f"Cannot apply PENDING as an explicit review decision for block {block_id}."
            )

        updated = deepcopy(page)
        target: Optional[ReviewedBlock] = None
        for block in updated.blocks:
            if block.block_id == block_id:
                target = block
                break
        if target is None:
            raise InvalidReviewActionError(f"Block {block_id} not found on page {page.page_number}.")

        original_snapshot = target.model_dump(exclude={"review"})

        if decision == ReviewDecision.CORRECTED:
            if corrected_text is None and corrected_block_type is None:
                raise InvalidReviewActionError(
                    f"CORRECTED requires corrected_text and/or corrected_block_type for block {block_id}."
                )
        elif corrected_text is not None or corrected_block_type is not None:
            raise InvalidReviewActionError(
                f"corrected_text/corrected_block_type only allowed with CORRECTED for block {block_id}."
            )

        target.review = BlockReview(
            decision=decision,
            reviewer_id=reviewer_id,
            timestamp=_utc_now(),
            corrected_text=corrected_text,
            corrected_block_type=corrected_block_type,
            reviewer_note=reviewer_note,
        )

        ReviewEnforcer.assert_block_machine_unchanged(
            VerifiedBlock(**original_snapshot),
            target,
        )
        return updated

    @staticmethod
    def auto_approve_safe_page(
        page: ReviewedPage,
        reviewer_id: str = "auto",
    ) -> ReviewedPage:
        """Pages with needs_review == False may be approved without block decisions."""
        if page.needs_review:
            return page
        updated = deepcopy(page)
        updated.page_review_decision = ReviewDecision.APPROVED
        updated.page_reviewer_id = reviewer_id
        return updated

    @staticmethod
    def can_complete_page_review(page: ReviewedPage) -> bool:
        return not ReviewEnforcer.unsafe_blocks_pending(page)

    @staticmethod
    def complete_page_review(page: ReviewedPage, reviewer_id: str) -> ReviewedPage:
        pending = ReviewEnforcer.unsafe_blocks_pending(page)
        if pending:
            ids = ", ".join(b.block_id for b in pending)
            raise IncompleteReviewError(
                f"Page {page.page_number} has unresolved unsafe blocks: {ids}. "
                "Every unsafe block requires APPROVED, REJECTED, or CORRECTED."
            )

        updated = deepcopy(page)
        updated.page_review_decision = ReviewDecision.APPROVED
        updated.page_reviewer_id = reviewer_id
        return updated

    @staticmethod
    def assert_page_approvable(page: ReviewedPage) -> None:
        if page.page_review_decision == ReviewDecision.PENDING:
            raise IncompleteReviewError(
                f"Page {page.page_number} review is still PENDING and cannot be finalized."
            )
        if ReviewEnforcer.unsafe_blocks_pending(page):
            raise IncompleteReviewError(
                f"Page {page.page_number} has unsafe blocks without explicit review decisions."
            )

    @staticmethod
    def finalize_document(document: ReviewedDocument) -> ReviewedDocument:
        for page in document.pages:
            ReviewEnforcer.assert_page_approvable(page)
        return document

    @staticmethod
    def merge_review_layer_update(
        original_page: ReviewedPage,
        updated_page: ReviewedPage,
        *,
        original_verified: Optional[VerifiedPage] = None,
    ) -> ReviewedPage:
        """
        Accept only review-layer mutations on an existing ReviewedPage.
        """
        baseline = original_verified or original_page
        ReviewEnforcer.assert_page_machine_unchanged(baseline, updated_page)

        allowed_block_changes = {"review"}
        for orig_block, upd_block in zip(original_page.blocks, updated_page.blocks):
            orig_dump = orig_block.model_dump()
            upd_dump = upd_block.model_dump()
            changed = {
                k
                for k in upd_dump
                if k not in allowed_block_changes and orig_dump.get(k) != upd_dump.get(k)
            }
            if changed:
                raise MachineEvidenceMutationError(
                    f"Block {orig_block.block_id} changed non-review fields: "
                    + ", ".join(sorted(changed))
                )

        allowed_page_changes = {"page_review_decision", "page_reviewer_id", "blocks"}
        orig_page_dump = original_page.model_dump()
        upd_page_dump = updated_page.model_dump()
        page_changed = {
            k
            for k in upd_page_dump
            if k not in allowed_page_changes and orig_page_dump.get(k) != upd_page_dump.get(k)
        }
        if page_changed:
            raise MachineEvidenceMutationError(
                f"Page {original_page.page_number} changed non-review fields: "
                + ", ".join(sorted(page_changed))
            )
        return updated_page

    @staticmethod
    def effective_block_text(block: ReviewedBlock) -> Optional[str]:
        if block.review and block.review.decision == ReviewDecision.CORRECTED:
            if block.review.corrected_text is not None:
                return block.review.corrected_text
        if block.review and block.review.decision == ReviewDecision.REJECTED:
            return None
        return block.final_text

    @staticmethod
    def effective_block_type(block: ReviewedBlock) -> BlockType:
        if (
            block.review
            and block.review.decision == ReviewDecision.CORRECTED
            and block.review.corrected_block_type is not None
        ):
            return block.review.corrected_block_type
        return block.block_type

    @staticmethod
    def critical_contradictions(page: ReviewedPage) -> List[dict]:
        items: List[dict] = []
        for c in page.page_contradictions:
            if c.severity == Severity.CRITICAL:
                items.append(
                    {
                        "scope": "page",
                        "code": c.code,
                        "message": c.message,
                        "block_ids": c.affected_block_ids,
                    }
                )
        for block in page.blocks:
            for c in block.contradictions:
                if c.severity == Severity.CRITICAL:
                    items.append(
                        {
                            "scope": "block",
                            "code": c.code,
                            "message": c.message,
                            "block_ids": [block.block_id, *c.affected_block_ids],
                        }
                    )
        return items

    @staticmethod
    def load_from_verified(
        verified: VerifiedDocument,
        *,
        source_verified_filename: Optional[str] = None,
        auto_approve_safe: bool = True,
        reviewer_id: str = "auto",
    ) -> ReviewedDocument:
        doc = ReviewedDocument.from_verified_document(
            verified,
            source_verified_filename=source_verified_filename,
        )
        if auto_approve_safe:
            doc.pages = [
                ReviewEnforcer.auto_approve_safe_page(p, reviewer_id=reviewer_id)
                for p in doc.pages
            ]
        return doc
