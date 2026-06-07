from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.reconciliation import OcrSpan, ReconciledBlock


class OrderedBlock(BaseModel):
    """
    A Phase 4 ReconciledBlock enriched with a deterministic reading-order index.

    All Phase 1–4 fields are copied by composition without mutation.
    Phase 5 adds only two new fields:

    reading_order_index:
        Integer sequence position of this block within the page.
        0-indexed. Assigned to ALL blocks, including HEADER, FOOTER,
        BACKGROUND, and ineligible blocks (they receive an index at the
        boundary positions — headers first, footers last).
        A value of -1 indicates that ordering failed for this specific block
        and it must be treated as unordered. This should be extremely rare
        and is always accompanied by an ordering_warning.

    ordering_warnings:
        Per-block warnings produced by the sequencer. Examples:
        - "Block spans a column gutter; assigned to dominant column by area."
        - "Block x-overlap with neighbour exceeded safe gutter threshold."
        These warnings feed directly into Phase 8 contradiction detection.
    """

    # ── Phase 2 fields (preserved exactly) ───────────────────────────────────
    block_id: str
    block_type: BlockType
    bbox: BoundingBox
    page_number: int = Field(..., ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    detection_source: DetectionSource = DetectionSource.SURYA
    needs_review: bool = False
    review_reason: Optional[str] = None
    raw_label: Optional[str] = None

    # ── Phase 3 fields (preserved exactly) ───────────────────────────────────
    text_spans: List[TextSpan] = Field(default_factory=list)
    extracted_text: Optional[str] = None
    mapping_warnings: List[str] = Field(default_factory=list)

    # ── Phase 4 fields (preserved exactly) ───────────────────────────────────
    ocr_spans: List[OcrSpan] = Field(default_factory=list)
    ocr_text: Optional[str] = None
    ocr_run_reason: Optional[str] = None
    final_text: Optional[str] = None
    text_source: str = "none"
    reconciliation_warnings: List[str] = Field(default_factory=list)

    # ── Phase 5 additions ────────────────────────────────────────────────────
    reading_order_index: int = Field(default=-1)
    ordering_warnings: List[str] = Field(default_factory=list)

    @classmethod
    def from_reconciled_block(cls, block: ReconciledBlock) -> "OrderedBlock":
        """
        Promote a Phase 4 ReconciledBlock to an OrderedBlock.
        All prior-phase fields are copied exactly. Phase 5 fields default to
        reading_order_index=-1 (unordered) and no warnings.
        """
        return cls(
            # Phase 2
            block_id=block.block_id,
            block_type=block.block_type,
            bbox=block.bbox,
            page_number=block.page_number,
            confidence=block.confidence,
            detection_source=block.detection_source,
            needs_review=block.needs_review,
            review_reason=block.review_reason,
            raw_label=block.raw_label,
            # Phase 3
            text_spans=block.text_spans,
            extracted_text=block.extracted_text,
            mapping_warnings=block.mapping_warnings,
            # Phase 4
            ocr_spans=block.ocr_spans,
            ocr_text=block.ocr_text,
            ocr_run_reason=block.ocr_run_reason,
            final_text=block.final_text,
            text_source=block.text_source,
            reconciliation_warnings=block.reconciliation_warnings,
        )


class OrderedPage(BaseModel):
    """
    Phase 5 output for a single page.

    All Phase 4 ReconciledPage fields are forwarded unchanged.
    The blocks list is replaced by OrderedBlock objects, each carrying
    a reading_order_index.

    reading_order_ambiguous:
        True when the sequencer cannot determine a visually safe order.
        This happens when:
        - Blocks overlap so heavily that column detection is undefined.
        - The ping-pong detector fires (alternating left-right columns).
        - Every detected gutter is crossed by ≥ 50% of blocks (no clean split).
        When True, blocks are sequenced by a stable Y-sort fallback and
        ordering_confidence is reduced to ≤ 0.5.
        Phase 8 must treat ambiguous pages as requiring review.

    ordering_confidence:
        A [0.0, 1.0] float indicating the sequencer's confidence in the
        produced order. Not a model confidence — a structural confidence.
        1.0 = clean single-column or clean multi-column with no spanning blocks.
        0.8 = multi-column with one or more spanning blocks handled.
        0.5 = column detection succeeded but ping-pong was borderline.
        0.3 = fell back to Y-sort due to layout chaos.
    """

    page_number: int = Field(..., ge=1)
    blocks: List[OrderedBlock] = Field(default_factory=list)

    # Forwarded from Phase 4
    orphan_spans: List[TextSpan] = Field(default_factory=list)
    render_width_px: int = Field(..., gt=0)
    render_height_px: int = Field(..., gt=0)
    render_dpi: int = Field(..., gt=0)
    page_needs_review: bool = False
    page_review_reason: Optional[str] = None
    page_ocr_triggered: bool = False

    # Phase 5 additions
    reading_order_ambiguous: bool = False
    ordering_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    ordering_warnings: List[str] = Field(default_factory=list)


class OrderedDocument(BaseModel):
    """
    Phase 5 output for the full document. Consumed by Phase 6 (table reconstruction).
    """
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[OrderedPage] = Field(default_factory=list)
