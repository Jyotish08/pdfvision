from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.mapping import MappedBlock, MappedPage, MappedDocument


class OcrSpan(BaseModel):
    """
    A single word or token returned by the OCR engine for a specific block crop.

    bbox is in absolute page pixel coordinates (same space as SemanticBlock.bbox),
    not relative to the crop origin. This is critical for Phase 5/6 downstream use.

    confidence is Tesseract's per-word confidence in [0, 100].
    We normalize it to [0.0, 1.0] immediately on construction.
    """
    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    # Absolute pixel coordinates on the rendered page image
    bbox: BoundingBox


class ReconciledBlock(BaseModel):
    """
    A Phase 3 MappedBlock enriched with Phase 4 OCR reconciliation data.

    Builds on MappedBlock by composition — all Phase 1, 2, and 3 fields are
    copied exactly without mutation. Phase 4 adds the OCR layer on top.

    Conflict resolution contract:
    - If digital text exists and is good:
        text_source = "digital", final_text = extracted_text, OCR skipped.
    - If block is empty and eligible:
        text_source = "ocr", final_text = ocr_text (or None if OCR returned nothing).
    - If digital text is corrupted:
        text_source = "ocr", final_text = ocr_text, extracted_text preserved.
    - If block is ineligible for OCR (FIGURE, BACKGROUND, UNKNOWN):
        text_source = "none" (if no digital text) or "digital" (if digital text exists).
        ocr_spans is always empty. OCR was never invoked.

    The original extracted_text from Phase 3 is NEVER deleted, regardless of
    what Phase 4 decides. It remains as machine evidence.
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

    # ── Phase 4 additions ────────────────────────────────────────────────────

    # OCR output for this block (empty list means OCR was not run or returned nothing)
    ocr_spans: List[OcrSpan] = Field(default_factory=list)

    # Joined text from ocr_spans, None if OCR was not run or returned nothing
    ocr_text: Optional[str] = None

    # Human-readable explanation for why OCR was (or was not) triggered
    ocr_run_reason: Optional[str] = None

    # The final resolved text for this block.
    # Consumers (Phase 5+) should always read this field, not extracted_text or ocr_text.
    final_text: Optional[str] = None

    # "digital" | "ocr" | "none"
    # "none" means both digital and OCR paths produced no usable text.
    text_source: str = "none"

    # Accumulated Phase 4 warnings (low-confidence OCR, partial OCR, etc.)
    reconciliation_warnings: List[str] = Field(default_factory=list)

    @classmethod
    def from_mapped_block(cls, block: MappedBlock) -> "ReconciledBlock":
        """
        Promote a Phase 3 MappedBlock to a ReconciledBlock.
        All fields are copied exactly. Phase 4 fields default to empty / None.
        No mutation of the original block.
        """
        return cls(
            # Phase 2 fields
            block_id=block.block_id,
            block_type=block.block_type,
            bbox=block.bbox,
            page_number=block.page_number,
            confidence=block.confidence,
            detection_source=block.detection_source,
            needs_review=block.needs_review,
            review_reason=block.review_reason,
            raw_label=block.raw_label,
            # Phase 3 fields
            text_spans=block.text_spans,
            extracted_text=block.extracted_text,
            mapping_warnings=block.mapping_warnings,
        )


class ReconciledPage(BaseModel):
    """
    Phase 4 output for a single page.

    Extends MappedPage by promoting its blocks to ReconciledBlock.
    Orphan spans and render metadata are forwarded unchanged.

    page_ocr_triggered is True if OCR was invoked on at least one block.
    A clean born-digital PDF should always have page_ocr_triggered = False.
    """

    page_number: int = Field(..., ge=1)
    blocks: List[ReconciledBlock] = Field(default_factory=list)

    # Forwarded from Phase 3 MappedPage unchanged
    orphan_spans: List[TextSpan] = Field(default_factory=list)
    render_width_px: int = Field(..., gt=0)
    render_height_px: int = Field(..., gt=0)
    render_dpi: int = Field(..., gt=0)

    # Inherited from Phase 3 (additive, never cleared)
    page_needs_review: bool = False
    page_review_reason: Optional[str] = None

    # True if OCR was triggered on at least one block on this page
    page_ocr_triggered: bool = False


class ReconciledDocument(BaseModel):
    """
    Phase 4 output for the full document. Consumed by Phase 5 (reading order).
    """
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[ReconciledPage] = Field(default_factory=list)
