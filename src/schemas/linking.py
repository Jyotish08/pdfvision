from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.reconciliation import OcrSpan
from src.schemas.tables import TableBlock, TablePage, TableStructure


class LinkedBlock(BaseModel):
    # Phase 2 fields
    block_id: str
    block_type: BlockType
    bbox: BoundingBox
    page_number: int = Field(..., ge=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    detection_source: DetectionSource = DetectionSource.SURYA
    needs_review: bool = False
    review_reason: Optional[str] = None
    raw_label: Optional[str] = None

    # Phase 3 fields
    text_spans: List[TextSpan] = Field(default_factory=list)
    extracted_text: Optional[str] = None
    mapping_warnings: List[str] = Field(default_factory=list)

    # Phase 4 fields
    ocr_spans: List[OcrSpan] = Field(default_factory=list)
    ocr_text: Optional[str] = None
    ocr_run_reason: Optional[str] = None
    final_text: Optional[str] = None
    text_source: str = "none"
    reconciliation_warnings: List[str] = Field(default_factory=list)

    # Phase 5 fields
    reading_order_index: int = Field(default=-1)
    ordering_warnings: List[str] = Field(default_factory=list)

    # Phase 6 fields
    table_structure: Optional[TableStructure] = None
    table_warnings: List[str] = Field(default_factory=list)
    downgraded_to_text: bool = False

    # Phase 7 fields
    linked_caption_id: Optional[str] = None
    linked_figure_id: Optional[str] = None
    is_decorative: bool = False
    link_warnings: List[str] = Field(default_factory=list)

    @classmethod
    def from_table_block(cls, block: TableBlock) -> "LinkedBlock":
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
            text_spans=block.text_spans,
            extracted_text=block.extracted_text,
            mapping_warnings=block.mapping_warnings,
            ocr_spans=block.ocr_spans,
            ocr_text=block.ocr_text,
            ocr_run_reason=block.ocr_run_reason,
            final_text=block.final_text,
            text_source=block.text_source,
            reconciliation_warnings=block.reconciliation_warnings,
            reading_order_index=block.reading_order_index,
            ordering_warnings=block.ordering_warnings,
            table_structure=block.table_structure,
            table_warnings=block.table_warnings,
            downgraded_to_text=block.downgraded_to_text,
        )


class LinkedPage(BaseModel):
    page_number: int = Field(..., ge=1)
    blocks: List[LinkedBlock] = Field(default_factory=list)

    # Forwarded from Phase 4/5/6 page outputs
    orphan_spans: List[TextSpan] = Field(default_factory=list)
    render_width_px: int = Field(..., gt=0)
    render_height_px: int = Field(..., gt=0)
    render_dpi: int = Field(..., gt=0)
    page_needs_review: bool = False
    page_review_reason: Optional[str] = None
    page_ocr_triggered: bool = False
    reading_order_ambiguous: bool = False
    ordering_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    ordering_warnings: List[str] = Field(default_factory=list)

    @classmethod
    def from_table_page(cls, page: TablePage, blocks: List[LinkedBlock]) -> "LinkedPage":
        return cls(
            page_number=page.page_number,
            blocks=blocks,
            orphan_spans=page.orphan_spans,
            render_width_px=page.render_width_px,
            render_height_px=page.render_height_px,
            render_dpi=page.render_dpi,
            page_needs_review=page.page_needs_review,
            page_review_reason=page.page_review_reason,
            page_ocr_triggered=page.page_ocr_triggered,
            reading_order_ambiguous=page.reading_order_ambiguous,
            ordering_confidence=page.ordering_confidence,
            ordering_warnings=page.ordering_warnings,
        )


class LinkedDocument(BaseModel):
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[LinkedPage] = Field(default_factory=list)
