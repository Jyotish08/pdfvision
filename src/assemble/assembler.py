from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from src.review.enforcer import IncompleteReviewError, ReviewEnforcer
from src.schemas.final import (
    AssemblyMetadata,
    AssemblyWarning,
    FinalBlock,
    FinalDocument,
    FinalPage,
    TextResolution,
)
from src.schemas.layout import BlockType
from src.schemas.review import ReviewDecision, ReviewedBlock, ReviewedDocument, ReviewedPage


class AssemblyError(Exception):
    """Base class for Phase 10 assembly errors."""


class IncompleteAssemblyError(AssemblyError):
    """Raised when review is incomplete or assembly preconditions fail."""


_ASSEMBLER_VERSION = "1.0.0"


def _sort_blocks(blocks: List[ReviewedBlock]) -> List[ReviewedBlock]:
    return sorted(blocks, key=lambda b: (b.reading_order_index, b.block_id))


def _block_review_state(block: ReviewedBlock) -> ReviewDecision:
    if block.review is None:
        return ReviewDecision.PENDING
    return block.review.decision


def _resolve_export_fields(
    block: ReviewedBlock,
) -> Tuple[bool, Optional[str], BlockType, TextResolution]:
    decision = _block_review_state(block)

    if decision == ReviewDecision.REJECTED:
        return False, None, ReviewEnforcer.effective_block_type(block), TextResolution.EXCLUDED

    if decision == ReviewDecision.PENDING:
        if block.is_safe:
            export_text = ReviewEnforcer.effective_block_text(block)
            export_type = ReviewEnforcer.effective_block_type(block)
            return True, export_text, export_type, TextResolution.MACHINE_FINAL
        return False, None, block.block_type, TextResolution.EXCLUDED

    export_text = ReviewEnforcer.effective_block_text(block)
    export_type = ReviewEnforcer.effective_block_type(block)
    if block.review and block.review.decision == ReviewDecision.CORRECTED:
        if block.review.corrected_text is not None:
            resolution = TextResolution.REVIEW_CORRECTION
        else:
            resolution = TextResolution.MACHINE_FINAL
    else:
        resolution = TextResolution.MACHINE_FINAL

    return True, export_text, export_type, resolution


class DocumentAssembler:
    """
    Phase 10 final assembly.

    Consumes a completed ReviewedDocument and emits a traceable FinalDocument
    without mutating machine evidence.
    """

    def __init__(self, *, assembler_version: str = _ASSEMBLER_VERSION):
        self.assembler_version = assembler_version

    def assert_assembly_ready(self, reviewed: ReviewedDocument) -> None:
        """Fail closed if review is not complete enough for assembly."""
        try:
            ReviewEnforcer.finalize_document(reviewed)
        except IncompleteReviewError as exc:
            raise IncompleteAssemblyError(str(exc)) from exc

        for page in reviewed.pages:
            if page.page_review_decision != ReviewDecision.APPROVED:
                raise IncompleteAssemblyError(
                    f"Page {page.page_number} is not approved "
                    f"(decision={page.page_review_decision.value})."
                )

            pending_unsafe = ReviewEnforcer.unsafe_blocks_pending(page)
            if pending_unsafe:
                ids = ", ".join(b.block_id for b in pending_unsafe)
                raise IncompleteAssemblyError(
                    f"Page {page.page_number} has unresolved unsafe blocks: {ids}."
                )

            for block in page.blocks:
                decision = _block_review_state(block)
                if not block.is_safe and decision == ReviewDecision.PENDING:
                    raise IncompleteAssemblyError(
                        f"Block {block.block_id} on page {page.page_number} "
                        "is unsafe and still PENDING."
                    )
                if decision == ReviewDecision.PENDING and block.review is not None:
                    raise IncompleteAssemblyError(
                        f"Block {block.block_id} on page {page.page_number} "
                        "has explicit PENDING review."
                    )

    def assemble(
        self,
        reviewed: ReviewedDocument,
        *,
        source_reviewed_filename: Optional[str] = None,
        assembled_at: Optional[datetime] = None,
    ) -> FinalDocument:
        self.assert_assembly_ready(reviewed)

        warnings: List[AssemblyWarning] = []
        excluded_ids: List[str] = []
        included_count = 0
        excluded_count = 0

        final_pages: List[FinalPage] = []
        for page in sorted(reviewed.pages, key=lambda p: p.page_number):
            final_blocks: List[FinalBlock] = []
            for block in _sort_blocks(page.blocks):
                included, export_text, export_type, resolution = _resolve_export_fields(block)
                decision = _block_review_state(block)

                if decision == ReviewDecision.REJECTED:
                    excluded_ids.append(block.block_id)
                    excluded_count += 1
                    warnings.append(
                        AssemblyWarning(
                            code="BLOCK_REJECTED",
                            message="Block excluded from export per human review.",
                            page_number=page.page_number,
                            block_id=block.block_id,
                        )
                    )
                elif included:
                    included_count += 1
                else:
                    excluded_count += 1

                final_blocks.append(
                    FinalBlock(
                        block_id=block.block_id,
                        page_number=block.page_number,
                        reading_order_index=block.reading_order_index,
                        included_in_export=included,
                        export_text=export_text,
                        export_block_type=export_type,
                        text_resolution=resolution,
                        source=deepcopy(block),
                        review=deepcopy(block.review) if block.review else None,
                    )
                )

            final_pages.append(
                FinalPage(
                    page_number=page.page_number,
                    page_review_decision=page.page_review_decision,
                    page_reviewer_id=page.page_reviewer_id,
                    blocks=final_blocks,
                    source=deepcopy(page),
                )
            )

        metadata = AssemblyMetadata(
            assembled_at=assembled_at or datetime.now(timezone.utc),
            assembler_version=self.assembler_version,
            source_reviewed_filename=source_reviewed_filename
            or reviewed.source_verified_filename,
            source_verified_filename=reviewed.source_verified_filename,
            warnings=warnings,
            excluded_block_ids=sorted(excluded_ids),
            included_block_count=included_count,
            excluded_block_count=excluded_count,
        )

        return FinalDocument(
            filename=reviewed.filename,
            total_pages=reviewed.total_pages,
            render_dpi=reviewed.render_dpi,
            metadata=metadata,
            pages=final_pages,
            source=deepcopy(reviewed),
        )


def export_markdown(document: FinalDocument) -> str:
    """Render included blocks as deterministic markdown (optional export)."""
    lines: List[str] = [f"# {document.filename}", ""]
    for page in document.pages:
        lines.append(f"## Page {page.page_number}")
        lines.append("")
        for block in page.blocks:
            if not block.included_in_export:
                continue
            text = (block.export_text or "").strip()
            if not text:
                continue
            if block.export_block_type == BlockType.TITLE:
                lines.append(f"### {text}")
            elif block.export_block_type == BlockType.TABLE:
                lines.append(text)
            else:
                lines.append(text)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
