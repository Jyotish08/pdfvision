from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource, SemanticBlock


class MappedBlock(BaseModel):
    """
    A Phase 2 SemanticBlock enriched with Phase 1 digital text spans.

    Extends SemanticBlock by composition, preserving ALL Phase 2 fields
    without mutation. The geometry (bbox, block_type, confidence, needs_review,
    review_reason, detection_source) is preserved exactly from Phase 2.

    text_spans contains the TextSpan objects whose centroid (in pixel space)
    fell inside this block's bbox. They are sorted in stable visual order
    (ascending y0, then x0 for ties) after assignment.

    extracted_text is the whitespace-joined string of span texts in that order.
    It is None only when text_spans is empty (empty block preserved for Phase 4 OCR).

    mapping_warnings accumulates human-readable strings whenever an assignment
    was ambiguous. Warnings never suppress data — they annotate it.
    """

    # ── Phase 2 fields (preserved exactly, never overwritten) ────────────────
    block_id: str
    block_type: BlockType
    bbox: BoundingBox
    page_number: int = Field(..., ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    detection_source: DetectionSource = DetectionSource.SURYA
    needs_review: bool = False
    review_reason: Optional[str] = None
    raw_label: Optional[str] = None

    # ── Phase 3 additions ────────────────────────────────────────────────────
    text_spans: List[TextSpan] = Field(default_factory=list)
    extracted_text: Optional[str] = None
    mapping_warnings: List[str] = Field(default_factory=list)

    @classmethod
    def from_semantic_block(cls, block: SemanticBlock) -> "MappedBlock":
        """
        Create a MappedBlock from a Phase 2 SemanticBlock with no spans yet.
        All Phase 2 fields are copied exactly. No mutation occurs.
        """
        return cls(
            block_id=block.block_id,
            block_type=block.block_type,
            bbox=block.bbox,
            page_number=block.page_number,
            confidence=block.confidence,
            detection_source=block.detection_source,
            needs_review=block.needs_review,
            review_reason=block.review_reason,
            raw_label=block.raw_label,
        )


class MappedPage(BaseModel):
    """
    The Phase 3 output for a single page.

    Contains:
    - blocks: All SemanticBlocks from Phase 2, promoted to MappedBlock.
              Empty blocks (no spans assigned) are preserved for Phase 4 OCR.
    - orphan_spans: TextSpan objects whose centroid (pixel space) fell inside
                    no SemanticBlock. These indicate a gap between Phase 1
                    and Phase 2 geometry that Phase 4 / Phase 8 must resolve.
    - page_needs_review: True if any block has mapping_warnings, or if
                         orphan_spans is non-empty, or if Phase 2 already
                         flagged the page.

    NOTE: page_needs_review is additive. If Phase 2 set it True, it stays True
    regardless of how clean the mapping is.
    """

    page_number: int = Field(..., ge=1)
    blocks: List[MappedBlock] = Field(default_factory=list)
    orphan_spans: List[TextSpan] = Field(default_factory=list)

    # Phase 2 render metadata forwarded for Phase 3 consumers
    render_width_px: int = Field(..., gt=0)
    render_height_px: int = Field(..., gt=0)
    render_dpi: int = Field(..., gt=0)

    page_needs_review: bool = False
    page_review_reason: Optional[str] = None


class MappedDocument(BaseModel):
    """
    Phase 3 output for the full document. Consumed by Phase 4 (OCR fallback).
    """

    filename: str
    total_pages: int
    render_dpi: int
    pages: List[MappedPage] = Field(default_factory=list)
