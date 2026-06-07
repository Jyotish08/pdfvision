from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

from src.schemas.core import BoundingBox, TextSpan
from src.schemas.layout import BlockType, DetectionSource
from src.schemas.ordering import OrderedBlock, OrderedPage
from src.schemas.reconciliation import OcrSpan


class TableCell(BaseModel):
    text: str
    bbox: BoundingBox
    row_index: int = Field(..., ge=0)
    col_index: int = Field(..., ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)


class TableStructure(BaseModel):
    num_rows: int = Field(..., ge=1)
    num_cols: int = Field(..., ge=1)
    cells: List[TableCell] = Field(default_factory=list)
    is_bordered: bool = False
    table_confidence: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_cells_in_bounds(self) -> "TableStructure":
        for cell in self.cells:
            if cell.row_index + cell.row_span > self.num_rows:
                raise ValueError(
                    f"Cell row span exceeds table bounds: row={cell.row_index}, "
                    f"row_span={cell.row_span}, num_rows={self.num_rows}"
                )
            if cell.col_index + cell.col_span > self.num_cols:
                raise ValueError(
                    f"Cell col span exceeds table bounds: col={cell.col_index}, "
                    f"col_span={cell.col_span}, num_cols={self.num_cols}"
                )
        return self


class TableBlock(BaseModel):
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

    @classmethod
    def from_ordered_block(cls, block: OrderedBlock) -> "TableBlock":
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
        )


class TablePage(BaseModel):
    page_number: int = Field(..., ge=1)
    blocks: List[TableBlock] = Field(default_factory=list)

    # Forwarded from Phase 4/5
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
    def from_ordered_page(cls, page: OrderedPage, blocks: List[TableBlock]) -> "TablePage":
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


class TableDocument(BaseModel):
    filename: str
    total_pages: int
    render_dpi: int
    pages: List[TablePage] = Field(default_factory=list)
